#!/usr/bin/env python3
"""Run tensorc --bench multiple times per example and summarize speedups & break-even."""

import argparse
import math
import os
import platform
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MODES = [
    "interpreter",
    "jit (no-opt, no-fuse)",
    "jit (O2, no-fuse)",
    "jit (O2, fused)",
]

DEFAULT_EXAMPLES: List[Tuple[str, int]] = [
    ("examples/mlp.tc", 50),
    ("examples/elemwise_chain.tc", 30),
]

ROW_RE = re.compile(
    r"^(interpreter|jit \(no-opt, no-fuse\)|jit \(O2, no-fuse\)|jit \(O2, fused\))\s+"
    r"(\d+)\s+"            # kernels
    r"(-|\d+\.\d+)\s+"     # compile (ms)
    r"(\d+\.\d+)\s+"       # median (us)
    r"(\d+\.\d+)\s+"       # min (us)
    r"(?:\d+\.\d+x|-)\s+"  # vs interp
    r"(?:\d+\.\d+x|-)\s+"  # vs O2-unfused
    r"(\S+)"               # max_err
    r"(.*)$"               # optional trailing text (e.g. FAIL)
)


def parse_bench_output(output: str) -> Dict[str, dict]:
    parsed: Dict[str, dict] = {}
    for line in output.splitlines():
        m = ROW_RE.match(line.strip())
        if not m:
            continue
        mode, kernels, compile_ms, median_us, min_us, max_err, tail = m.groups()
        if "FAIL" in tail:
            raise RuntimeError(f"verification FAILED for mode '{mode}': {line}")
        parsed[mode] = {
            "kernels": int(kernels),
            "compile_ms": None if compile_ms == "-" else float(compile_ms),
            "median_us": float(median_us),
            "min_us": float(min_us),
            "max_err": max_err,
        }
    missing = [mode for mode in MODES if mode not in parsed]
    if missing:
        raise RuntimeError(f"missing benchmark rows {missing} in output:\n{output}")
    return parsed


def format_range(vals: List[float], decimals: int = 2, suffix: str = "") -> str:
    med = statistics.median(vals)
    lo = min(vals)
    hi = max(vals)
    return f"{med:.{decimals}f}{suffix} (range {lo:.{decimals}f}..{hi:.{decimals}f}{suffix})"


def print_machine_specs(build_dir: Path) -> None:
    cpu = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break

    ram = "unknown"
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram = f"{kb / (1024 * 1024):.1f} GiB"
                break

    os_name = platform.platform()
    os_release = Path("/etc/os-release")
    if os_release.is_file():
        for line in os_release.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("PRETTY_NAME="):
                os_name = line.split("=", 1)[1].strip().strip('"')
                break

    build_type = "unknown"
    cmake_cache = build_dir / "CMakeCache.txt"
    if cmake_cache.is_file():
        for line in cmake_cache.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("CMAKE_BUILD_TYPE:"):
                build_type = line.split("=", 1)[1].strip()
                break

    print("Environment")
    print(f"  OS:         {os_name} ({platform.release()})")
    print(f"  CPU:        {cpu} ({os.cpu_count()} logical cores)")
    print(f"  RAM:        {ram}")
    print(f"  Build type: {build_type}")
    print()


def breakeven_runs(compile_ms: float, interp_us: float, jit_us: float) -> Optional[Tuple[float, int]]:
    saving_us = interp_us - jit_us
    if saving_us <= 0.0:
        return None
    exact = (compile_ms * 1000.0) / saving_us
    runs = math.floor(exact) + 1
    return exact, runs


def run_example(
    bin_path: str,
    example_path: str,
    iters: int,
    runs: int,
    seed: int,
) -> None:
    print(f"=== {example_path} (runs={runs}, iters={iters}, seed={seed}) ===")
    all_runs: List[Dict[str, dict]] = []
    for r in range(1, runs + 1):
        cmd = [bin_path, example_path, "--bench", "--iters", str(iters), "--seed", str(seed)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
                f"{proc.stdout}{proc.stderr}"
            )
        parsed = parse_bench_output(proc.stdout)
        all_runs.append(parsed)
        o2_u = parsed["jit (O2, no-fuse)"]
        o2_f = parsed["jit (O2, fused)"]
        interp = parsed["interpreter"]
        sp = o2_u["median_us"] / o2_f["median_us"]
        print(
            f"  run {r}: interp={interp['median_us']:.1f} us | "
            f"O2-unfused={o2_u['median_us']:.1f} us (compile {o2_u['compile_ms']:.2f} ms) | "
            f"O2-fused={o2_f['median_us']:.1f} us (compile {o2_f['compile_ms']:.2f} ms) | "
            f"fusion={sp:.2f}x | max_err={o2_f['max_err']}"
        )

    print()
    print(f"{'Mode':<24} {'Kernels':>7} {'Compile (ms) median (range)':>34} {'Run (us) median (range)':>34}")
    print("-" * 102)
    for mode in MODES:
        kernels = all_runs[0][mode]["kernels"]
        med_runs = [d[mode]["median_us"] for d in all_runs]
        run_str = format_range(med_runs, decimals=1)
        if all_runs[0][mode]["compile_ms"] is not None:
            comp_vals = [d[mode]["compile_ms"] for d in all_runs]
            comp_str = format_range(comp_vals, decimals=2)
        else:
            comp_str = "-"
        print(f"{mode:<24} {kernels:>7} {comp_str:>34} {run_str:>34}")

    speedups = [
        d["jit (O2, no-fuse)"]["median_us"] / d["jit (O2, fused)"]["median_us"]
        for d in all_runs
    ]
    print()
    print(f"Fusion speedup (O2 fused vs O2 unfused): {format_range(speedups, decimals=2, suffix='x')}")

    interp_med = statistics.median([d["interpreter"]["median_us"] for d in all_runs])
    for mode in ("jit (O2, fused)", "jit (O2, no-fuse)"):
        comp_med = statistics.median([d[mode]["compile_ms"] for d in all_runs])
        jit_med = statistics.median([d[mode]["median_us"] for d in all_runs])
        be = breakeven_runs(comp_med, interp_med, jit_med)
        if be is None:
            print(
                f"Break-even vs interpreter ({mode}): never "
                f"(JIT median {jit_med:.1f} us >= interp median {interp_med:.1f} us)"
            )
        else:
            exact, whole = be
            print(
                f"Break-even vs interpreter ({mode}): {whole} runs "
                f"(exact {exact:.1f}, compile {comp_med:.2f} ms, saving {interp_med - jit_med:.1f} us/run)"
            )
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Repeated benchmark runner for tensorc.")
    parser.add_argument("--bin", default="./build/tensorc", help="Path to tensorc binary")
    parser.add_argument("--runs", type=int, default=5, help="Number of --bench invocations per example")
    parser.add_argument("--seed", type=int, default=42, help="Input RNG seed")
    parser.add_argument(
        "--iters",
        type=int,
        default=0,
        help="Override --iters for all examples (0 = defaults: mlp=50, elemwise_chain=30)",
    )
    args = parser.parse_args()

    if args.runs < 1:
        print("error: --runs must be at least 1", file=sys.stderr)
        return 2
    if not os.path.isfile(args.bin):
        print(f"error: binary not found: {args.bin}", file=sys.stderr)
        return 2

    print_machine_specs(Path(args.bin).resolve().parent)
    for example_path, default_iters in DEFAULT_EXAMPLES:
        iters = args.iters if args.iters > 0 else default_iters
        run_example(args.bin, example_path, iters, args.runs, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
