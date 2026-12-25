# tensorc

A small, from-scratch JIT-compiled tensor compiler written in **C++17** and **LLVM 18** (`ORC LLJIT` + New Pass Manager). It parses a minimal tensor DSL, lowers expressions to a shape-checked DAG, checks output against a plain C++ reference interpreter, applies greedy operator fusion, and JIT-compiles x86-64 machine code directly in memory.

## Pipeline

```text
program.tc
  -> Lexer (`src/lexer.{hpp,cpp}`)                    # text -> token stream with 1-based line:col
  -> Parser (`src/parser.{hpp,cpp}`)                  # recursive descent -> AST (precedence by call depth)
  -> Graph IR (`src/graph.{hpp,cpp}`)                 # topologically sorted, shape-checked DAG
  -> Reference Interpreter (`src/interpreter.{hpp,cpp}`)  # C++ oracle (--verify / --bench)
  -> Fusion Pass (`src/fusion.{hpp,cpp}`)             # greedy reverse-topo grouping + Const inlining
  -> LLVM 18 Backend (`src/jit.{hpp,cpp}`)            # IR gen -> verify -> PassBuilder O2 -> verify -> ORC LLJIT
  -> void run(float** buffers)                        # executes native host machine code
```

Key design choices:
* **Buffer-per-node ABI:** `void run(float** buffers)` indexes directly by graph node ID so the interpreter and JIT share identical seeded input layouts.
* **Fusion rules:** Absorbs single-use, same-shape, non-output producers into the consumer loop nest (at most one `MatMul` per group, never absorbing `MatMul` operands or declared outputs) and inlines non-output `Const` nodes as `ConstantFP` immediates.
* **Pointer safety:** Kernels are marked `noinline` (keeping `--emit-llvm` readable and fusion visible) with `noalias` on deduplicated external pointer parameters (so aliased expressions like `x - x` or `relu(A @ A + A)` never violate `noalias`).
* **Strict IEEE-754 order:** No fast-math is enabled; `relu` lowers to `fcmp ogt 0.0` + `select` (flushing `-0.0` to `+0.0`).
* **Shared verification check:** `--verify` and `--bench` share one `compare_buffer()` helper in `src/main.cpp`: pass if `jit == ref`, or if both values are finite and `|jit - ref| <= 1e-5 + 1e-5 * |ref|` (evaluated in `double`); otherwise fail, including on `NaN`.

## Language

```text
# Matrix-vector MLP layer
input W[512, 784]
input x[784]
input b[512]
y = relu(W @ x + b)
output y
```

Supported constructs:
* `input name[d1]` (1D) or `input name[d1, d2]` (2D) with positive integer dimensions
* Single-assignment statements `name = expr` (no self-reference)
* One or more unique `output name` declarations
* `#` comments, parentheses, numeric literals (including unary `-` on literals)
* Elementwise `+`, `-`, `*` (exact shape match or true scalar broadcasting)
* Matrix multiply `@` (`[M, K] @ [K] -> [M]` and `[M, K] @ [K, N] -> [M, N]`)
* Activation `relu(expr)` (shape-preserving)

## Build and Test

Requires CMake 3.20+, a C++17 compiler, Ninja (optional), LLVM 18 development packages, and Python 3 (for fuzz and benchmark scripts).

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

CTest runs:
* `tensorc_cli` (`tests/test_cli.sh`): end-to-end CLI, IR kernel count, vectorization, exact math, fusion boundary, aliasing, edge-shape, diagnostic, `--verify`, and `--bench` checks.
* `tensorc_fuzz` (`tests/fuzz.py --count 30 --seed 12345`): random valid programs verified both fused and with `--no-fuse`.

Run the longer fuzz pass or repeated benchmarks manually:

```bash
python3 tests/fuzz.py --bin ./build/tensorc --count 500 --seed 12345
python3 scripts/bench.py --bin ./build/tensorc --runs 5 --seed 42
```

GitHub Actions (`.github/workflows/ci.yml`) installs LLVM 18 on `ubuntu-24.04`, builds in `Release`, and runs CTest on pushes to `main` and pull requests.

## Usage

```text
tensorc <program.tc> [--emit-graph] [--emit-llvm] [--no-opt] [--no-fuse] [--verify] [--bench] [--iters N] [--seed N]
```

| Flag | Description |
| --- | --- |
| `--emit-graph` | Print the Graph IR and (unless `--no-fuse`) the fusion plan |
| `--emit-llvm` | Print the LLVM IR module (post-`O2` unless `--no-opt`) |
| `--no-opt` | Disable LLVM `O2` IR optimization and set backend codegen opt to `None` |
| `--no-fuse` | Emit one kernel per graph node instead of fusing |
| `--verify` | Compare JIT outputs against the C++ reference interpreter (`atol=1e-5, rtol=1e-5`) |
| `--bench` | Time `JitEngine` compilation (`ms`) and benchmark all 4 modes on identical seeded inputs |
| `--iters N` | Timed iterations for `--bench` (default: `50`) |
| `--seed N` | Deterministic RNG seed for `[-1, 1)` float32 inputs (default: `42`) |

## Before / After Fusion IR (`examples/elemwise_chain.tc`)

For `y = relu((a + b) * 2.0 - 0.5)` on `1,048,576` floats (after LLVM `O2`):

**Before (`--no-fuse`, 395 lines, 6 kernels, 4 vectorized loops):**

```llvm
define void @run(ptr nocapture readonly %buffers) local_unnamed_addr #0 {
entry:
  %slot2 = getelementptr inbounds ptr, ptr %buffers, i64 2
  %buf2 = load ptr, ptr %slot2, align 8
  %buf0 = load ptr, ptr %buffers, align 8
  %slot1 = getelementptr inbounds ptr, ptr %buffers, i64 1
  %buf1 = load ptr, ptr %slot1, align 8
  tail call void @k_add_2(ptr %buf2, ptr %buf0, ptr %buf1)
  %slot3 = getelementptr inbounds ptr, ptr %buffers, i64 3
  %buf3 = load ptr, ptr %slot3, align 8
  tail call void @k_const_3(ptr %buf3)
  %slot4 = getelementptr inbounds ptr, ptr %buffers, i64 4
  %buf4 = load ptr, ptr %slot4, align 8
  tail call void @k_mul_4(ptr %buf4, ptr %buf2, ptr %buf3)
  %slot5 = getelementptr inbounds ptr, ptr %buffers, i64 5
  %buf5 = load ptr, ptr %slot5, align 8
  tail call void @k_const_5(ptr %buf5)
  %slot6 = getelementptr inbounds ptr, ptr %buffers, i64 6
  %buf6 = load ptr, ptr %slot6, align 8
  tail call void @k_sub_6(ptr %buf6, ptr %buf4, ptr %buf5)
  %slot7 = getelementptr inbounds ptr, ptr %buffers, i64 7
  %buf7 = load ptr, ptr %slot7, align 8
  tail call void @k_relu_7(ptr %buf7, ptr %buf6)
  ret void
}
```

**After (default fused, 128 lines, 1 kernel, 1 vectorized loop):**

```llvm
define void @run(ptr nocapture readonly %buffers) local_unnamed_addr #0 {
entry:
  %slot7 = getelementptr inbounds ptr, ptr %buffers, i64 7
  %buf7 = load ptr, ptr %slot7, align 8
  %buf0 = load ptr, ptr %buffers, align 8
  %slot1 = getelementptr inbounds ptr, ptr %buffers, i64 1
  %buf1 = load ptr, ptr %slot1, align 8
  tail call void @k_fused_add_mul_sub_relu_7(ptr %buf7, ptr %buf0, ptr %buf1)
  ret void
}
```

Inside `@k_fused_add_mul_sub_relu_7` (first 8-wide lane shown from `vector.body`), the three intermediates stay in `<8 x float>` registers and both constants are inlined:

```llvm
  %wide.load = load <8 x float>, ptr %0, align 4
  %wide.load5 = load <8 x float>, ptr %4, align 4
  %8 = fadd <8 x float> %wide.load, %wide.load5
  %12 = fmul <8 x float> %8, <float 2.000000e+00, ...>
  %16 = fadd <8 x float> %12, <float -5.000000e-01, ...>
  %20 = fcmp ogt <8 x float> %16, zeroinitializer
  %24 = select <8 x i1> %20, <8 x float> %16, <8 x float> zeroinitializer
  store <8 x float> %24, ptr %28, align 4
```

## Benchmarks

Measured with `python3 scripts/bench.py --bin ./build/tensorc --runs 5 --seed 42`:
* **OS:** Ubuntu 24.04.1 LTS (`6.6.87.2-microsoft-standard-WSL2`)
* **CPU:** 12th Gen Intel(R) Core(TM) i7-12700H (20 logical cores)
* **RAM:** 7.6 GiB visible to WSL2
* **Toolchain:** `Release` build, GCC 13.3.0, LLVM 18.1.3, `warmup=5`, `seed=42`
* **Verification:** `max_err = 0` on every reported run. (`jit (no-opt, no-fuse)` is the first JIT mode per process, so its compile time includes one-time `init_native_target_once()`.)

### `examples/mlp.tc` (`[512, 784] @ [784] + [512] -> relu`, 5 runs × 50 iters)

| Mode | Kernels | Compile (ms) median (range) | Run (us) median (range) |
| --- | ---: | ---: | ---: |
| `interpreter` | 3 | - | 211.0 (210.6..217.7) |
| `jit (no-opt, no-fuse)` | 3 | 3.20 (2.80..3.82) | 1685.6 (1669.7..1782.0) |
| `jit (O2, no-fuse)` | 3 | 14.07 (13.86..14.74) | 218.4 (217.6..227.5) |
| `jit (O2, fused)` | 1 | 7.25 (6.75..8.06) | 217.9 (217.7..221.7) |

* **Fusion speedup (`O2` fused vs `O2` unfused):** `1.00x` median (range `0.99..1.05x`).
* **Break-even vs interpreter:** never on these medians (`jit (O2, fused)` `217.9 us` and `jit (O2, no-fuse)` `218.4 us` vs `interpreter` `211.0 us`).

### `examples/elemwise_chain.tc` (`relu((a + b) * 2.0 - 0.5)` on 1M floats, 5 runs × 30 iters)

| Mode | Kernels | Compile (ms) median (range) | Run (us) median (range) |
| --- | ---: | ---: | ---: |
| `interpreter` | 6 | - | 1781.5 (1623.7..1989.9) |
| `jit (no-opt, no-fuse)` | 6 | 2.88 (2.81..3.51) | 4873.1 (3713.4..5507.7) |
| `jit (O2, no-fuse)` | 6 | 18.53 (17.64..19.32) | 1170.3 (1149.7..1191.3) |
| `jit (O2, fused)` | 1 | 7.57 (7.44..7.75) | 281.2 (268.2..297.8) |

* **Fusion speedup (`O2` fused vs `O2` unfused):** `4.24x` median (range `3.87..4.35x`).
* **Break-even vs interpreter (`compile / (interp - jit)` using medians):**
  * `jit (O2, fused)`: **6 runs** (`5.0` exact; `7.57 ms` compile, `1500.3 us/run` saved).
  * `jit (O2, no-fuse)`: **31 runs** (`30.3` exact; `18.53 ms` compile, `611.2 us/run` saved).

## Limitations

* CPU only and single-threaded; `float32` only; static shapes; scalars, 1D, and 2D tensors only.
* No vector `@` vector (`lhs` must be 2D), and no broadcasting except true scalars.
* Matrix multiply is a naive triple loop (`i-j-k` for 2D@2D, `i-k` for 2D@1D) with no tiling. Without fast-math, its reduction isn't vectorized (on `mlp.tc`, `O2` unrolls the scalar `fadd` loop 14x).
* Fusion is greedy (`build_fusion_plan` in `src/fusion.cpp`). It does not fuse multi-use values, declared outputs, or `MatMul` operands.
* Fusion gave no speedup on the matmul-dominated example (`examples/mlp.tc`: `1.00x` median, range `0.99..1.05x`).
* No constant folding or common subexpression elimination in the graph IR or fusion pass (non-output `Const` nodes are inlined as `ConstantFP` operands in LLVM IR).
* Buffers are still allocated in `allocate_buffers()` for intermediate values that fusion eliminates.
* Benchmarks are warm-cache (`warmup=5`), measured on one laptop under WSL2.
* Random fuzz testing (`tests/fuzz.py`: 500 programs / 1000 runs passed with `master_seed=12345`) lowers the risk of bugs but does not prove correctness.
