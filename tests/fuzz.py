#!/usr/bin/env python3
"""Generate and verify random valid tensorc programs (fused and --no-fuse)."""

import argparse
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

Shape = Tuple[int, ...]

DIMS = [1, 2, 3, 4, 5, 7, 8, 9]
ELEM_OPS = ["+", "-", "*"]


class ProgramGenerator:
    def __init__(self, rng: random.Random, max_depth: int = 3, max_inputs: int = 8):
        self.rng = rng
        self.max_depth = max_depth
        self.max_inputs = max_inputs
        self.inputs: List[Tuple[str, Shape]] = []
        self.vars: Dict[str, Shape] = {}
        self.var_order: List[str] = []
        self.next_in = 0
        self.next_var = 0
        self.assigns: List[Tuple[str, str]] = []
        self.outputs: List[str] = []

    def add_input(self, shape: Shape) -> str:
        name = f"in{self.next_in}"
        self.next_in += 1
        self.inputs.append((name, shape))
        self.vars[name] = shape
        self.var_order.append(name)
        return name

    def rand_dim(self) -> int:
        return self.rng.choice(DIMS)

    def rand_shape(self, allow_scalar: bool = False) -> Shape:
        r = self.rng.random()
        if allow_scalar and r < 0.2:
            return ()
        if r < 0.55:
            return (self.rand_dim(),)
        return (self.rand_dim(), self.rand_dim())

    def rand_const(self) -> str:
        # Small finite float literals; include 0.0 and negative literals.
        special = self.rng.random()
        if special < 0.1:
            return "0.0"
        if special < 0.15:
            return "-0.0"
        val = self.rng.uniform(-2.0, 2.0)
        return f"{val:.2f}"

    def pick_var_with_shape(self, shape: Shape) -> Optional[str]:
        candidates = [name for name, s in self.vars.items() if s == shape]
        if not candidates:
            return None
        return self.rng.choice(candidates)

    def gen_expr(self, target_shape: Optional[Shape], depth: int) -> Tuple[str, Shape]:
        # Base case: variable or scalar constant.
        if depth <= 0:
            if target_shape is None:
                if self.var_order and self.rng.random() < 0.8:
                    name = self.rng.choice(self.var_order)
                    return name, self.vars[name]
                return self.rand_const(), ()
            if target_shape == ():
                name = self.pick_var_with_shape(())
                if name is not None and self.rng.random() < 0.5:
                    return name, ()
                return self.rand_const(), ()
            name = self.pick_var_with_shape(target_shape)
            if name is not None:
                return name, target_shape
            return self.add_input(target_shape), target_shape

        choice = self.rng.random()

        # Occasional leaf even before depth 0 for varied shapes/reuse.
        if choice < 0.22:
            return self.gen_expr(target_shape, 0)

        # relu(expr)
        if choice < 0.42:
            inner, shape = self.gen_expr(target_shape, depth - 1)
            return f"relu({inner})", shape

        # matmul '@' (when allowed by target_shape)
        can_mm = (
            target_shape is None
            or len(target_shape) in (1, 2)
        )
        if can_mm and choice < 0.65:
            expr = self._try_gen_matmul(target_shape, depth - 1)
            if expr is not None:
                return expr

        # Elementwise +, -, *
        op = self.rng.choice(ELEM_OPS)
        if target_shape is None:
            lhs_expr, lhs_shape = self.gen_expr(None, depth - 1)
            if lhs_shape == ():
                rhs_expr, rhs_shape = self.gen_expr(None, depth - 1)
                return f"({lhs_expr} {op} {rhs_expr})", rhs_shape
            # Same shape or scalar broadcast on RHS.
            if self.rng.random() < 0.25:
                rhs_expr, _ = self.gen_expr((), depth - 1)
            else:
                # Frequently reuse an exact variable to exercise aliasing (e.g. x - x).
                if self.rng.random() < 0.25:
                    rhs_expr = lhs_expr
                else:
                    rhs_expr, _ = self.gen_expr(lhs_shape, depth - 1)
            return f"({lhs_expr} {op} {rhs_expr})", lhs_shape

        if target_shape == ():
            lhs_expr, _ = self.gen_expr((), depth - 1)
            rhs_expr, _ = self.gen_expr((), depth - 1)
            return f"({lhs_expr} {op} {rhs_expr})", ()

        # Non-scalar target_shape: match shape on both sides, or broadcast scalar on one side.
        mode = self.rng.random()
        if mode < 0.15:
            lhs_expr, _ = self.gen_expr((), depth - 1)
            rhs_expr, _ = self.gen_expr(target_shape, depth - 1)
        elif mode < 0.30:
            lhs_expr, _ = self.gen_expr(target_shape, depth - 1)
            rhs_expr, _ = self.gen_expr((), depth - 1)
        elif mode < 0.45:
            lhs_expr, _ = self.gen_expr(target_shape, depth - 1)
            rhs_expr = lhs_expr
        else:
            lhs_expr, _ = self.gen_expr(target_shape, depth - 1)
            rhs_expr, _ = self.gen_expr(target_shape, depth - 1)
        return f"({lhs_expr} {op} {rhs_expr})", target_shape

    def _try_gen_matmul(self, target_shape: Optional[Shape], depth: int) -> Optional[Tuple[str, Shape]]:
        # Check if we can pair two existing compatible variables first (exercises consecutive matmuls / A @ A).
        if target_shape is None:
            pairs: List[Tuple[str, str, Shape]] = []
            for a, sa in self.vars.items():
                if len(sa) != 2:
                    continue
                for b, sb in self.vars.items():
                    if len(sb) == 1 and sa[1] == sb[0]:
                        pairs.append((a, b, (sa[0],)))
                    elif len(sb) == 2 and sa[1] == sb[0]:
                        pairs.append((a, b, (sa[0], sb[1])))
            if pairs and self.rng.random() < 0.4:
                a, b, out_shape = self.rng.choice(pairs)
                return f"({a} @ {b})", out_shape

        # Otherwise build [M, K] @ [K] or [M, K] @ [K, N].
        if target_shape is None:
            m = self.rand_dim()
            k = self.rand_dim()
            if self.rng.random() < 0.5:
                out_shape: Shape = (m,)
                rhs_shape: Shape = (k,)
            else:
                n = self.rand_dim()
                out_shape = (m, n)
                rhs_shape = (k, n)
        elif len(target_shape) == 1:
            m = target_shape[0]
            k = self.rand_dim()
            out_shape = (m,)
            rhs_shape = (k,)
        elif len(target_shape) == 2:
            m, n = target_shape
            k = self.rand_dim()
            out_shape = (m, n)
            rhs_shape = (k, n)
        else:
            return None

        lhs_shape: Shape = (m, k)
        # Ensure we don't exceed max_inputs when recursing.
        needed = 0
        if self.pick_var_with_shape(lhs_shape) is None:
            needed += 1
        if self.pick_var_with_shape(rhs_shape) is None:
            needed += 1
        if len(self.inputs) + needed > self.max_inputs:
            return None

        # Prefer depth=0 occasionally so we hit both pure matmul and nested matmul epilogues/chains.
        lhs_expr, _ = self.gen_expr(lhs_shape, depth if self.rng.random() < 0.35 else 0)
        rhs_expr, _ = self.gen_expr(rhs_shape, depth if self.rng.random() < 0.35 else 0)
        return f"({lhs_expr} @ {rhs_expr})", out_shape

    def generate(self) -> str:
        # Seed initial inputs (ensure mix of 1D and 2D).
        init_count = self.rng.randint(1, 3)
        for _ in range(init_count):
            self.add_input(self.rand_shape(allow_scalar=False))

        # Generate 2 to 6 single-assignment statements.
        num_assigns = self.rng.randint(2, 6)
        for _ in range(num_assigns):
            # Occasionally force a scalar assignment or target an existing shape to encourage reuse.
            r = self.rng.random()
            if r < 0.15:
                target: Optional[Shape] = ()
            elif r < 0.45 and self.var_order:
                target = self.vars[self.rng.choice(self.var_order)]
            else:
                target = None
            depth = self.rng.randint(1, self.max_depth)
            expr, shape = self.gen_expr(target, depth)
            name = f"v{self.next_var}"
            self.next_var += 1
            self.assigns.append((name, expr))
            self.vars[name] = shape
            self.var_order.append(name)

        # Pick 1 to 3 unique outputs, favoring the last assignment plus random earlier values.
        last_var = self.assigns[-1][0]
        self.outputs.append(last_var)
        extra_count = self.rng.randint(0, min(2, len(self.var_order) - 1))
        pool = [name for name in self.var_order if name != last_var]
        if extra_count > 0:
            self.outputs.extend(self.rng.sample(pool, extra_count))

        lines: List[str] = []
        for name, shape in self.inputs:
            dims = ", ".join(str(d) for d in shape)
            lines.append(f"input {name}[{dims}]")
        for name, expr in self.assigns:
            lines.append(f"{name} = {expr}")
        for name in self.outputs:
            lines.append(f"output {name}")
        return "\n".join(lines) + "\n"


def save_failure(
    save_dir: Path,
    idx: int,
    master_seed: int,
    input_seed: int,
    mode: str,
    program: str,
    output: str,
) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / f"fail_{idx:04d}_seed_{input_seed}_{mode}.tc"
    header = (
        f"# fuzz failure: idx={idx} master_seed={master_seed} "
        f"input_seed={input_seed} mode={mode}\n"
    )
    path.write_text(header + program, encoding="utf-8")
    log_path = path.with_suffix(".log")
    log_path.write_text(output, encoding="utf-8")
    return path


def run_case(
    bin_path: str,
    tc_path: Path,
    input_seed: int,
    extra_flags: List[str],
) -> Tuple[bool, str]:
    cmd = [bin_path, str(tc_path), "--verify", "--seed", str(input_seed)] + extra_flags
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = proc.stdout + proc.stderr
    ok = (
        proc.returncode == 0
        and "VERIFY PASS:" in proc.stdout
        and "VERIFY FAIL" not in combined
    )
    return ok, combined


def main() -> int:
    parser = argparse.ArgumentParser(description="Fuzz test tensorc with random valid programs.")
    parser.add_argument("--bin", required=True, help="Path to tensorc binary")
    parser.add_argument("--count", type=int, default=500, help="Number of programs to generate")
    parser.add_argument("--seed", type=int, default=12345, help="Master RNG seed")
    parser.add_argument("--max-depth", type=int, default=3, help="Max expression depth")
    parser.add_argument(
        "--save-dir",
        default="fuzz_failures",
        help="Directory to save failing programs and logs",
    )
    args = parser.parse_args()

    if args.count < 1:
        print("error: --count must be at least 1", file=sys.stderr)
        return 2
    if not os.path.isfile(args.bin):
        print(f"error: binary not found: {args.bin}", file=sys.stderr)
        return 2

    master_rng = random.Random(args.seed)
    save_dir = Path(args.save_dir)

    failures = 0
    passed = 0
    with tempfile.TemporaryDirectory(prefix="tensorc_fuzz_") as td:
        tmp_path = Path(td) / "prog.tc"
        for idx in range(args.count):
            prog_seed = master_rng.randrange(0, 2**32)
            input_seed = master_rng.randrange(0, 2**32)
            gen = ProgramGenerator(random.Random(prog_seed), max_depth=args.max_depth)
            program = gen.generate()
            tmp_path.write_text(program, encoding="utf-8")

            for mode, flags in (("fused", []), ("no_fuse", ["--no-fuse"])):
                ok, combined = run_case(args.bin, tmp_path, input_seed, flags)
                if ok:
                    passed += 1
                else:
                    failures += 1
                    saved = save_failure(
                        save_dir, idx, args.seed, input_seed, mode, program, combined
                    )
                    print(
                        f"FAIL: idx={idx} prog_seed={prog_seed} input_seed={input_seed} "
                        f"mode={mode} saved={saved}",
                        file=sys.stderr,
                    )
                    print(combined.strip(), file=sys.stderr)
                    # Stop at first failure so it can be investigated right away.
                    print(
                        f"Fuzz summary: {passed} passed, {failures} failed "
                        f"(out of {idx + 1} programs attempted, master_seed={args.seed})",
                        file=sys.stderr,
                    )
                    return 1

    print(
        f"Fuzz PASS: {args.count} programs ({passed} runs: fused + --no-fuse), "
        f"0 failures (master_seed={args.seed})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
