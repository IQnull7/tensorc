# tensorc

A small, from-scratch JIT-compiled tensor compiler written in **C++17** and **LLVM 18** (`ORC LLJIT` + New Pass Manager). It parses a minimal tensor DSL, lowers expressions to a shape-checked DAG, verifies output against a plain C++ reference interpreter, applies greedy operator fusion, and JIT-compiles x86-64 machine code directly in memory.

## Architecture

```text
program.tc
  -> Lexer (`src/lexer.{hpp,cpp}`)           # text -> token stream with line:col tracking
  -> Parser (`src/parser.{hpp,cpp}`)         # recursive descent -> AST (precedence by call depth)
  -> Graph IR (`src/graph.{hpp,cpp}`)        # topologically sorted, shape-checked DAG
  -> Reference Interpreter (`src/interpreter.{hpp,cpp}`)  # C++ oracle (optional --verify / --bench)
  -> Fusion Pass (`src/fusion.{hpp,cpp}`)    # greedy reverse-topo grouping + Const inlining
  -> LLVM 18 Backend (`src/jit.{hpp,cpp}`)   # IR gen -> verify -> PassBuilder O2 -> verify -> ORC LLJIT
  -> void run(float** buffers)               # executes native host machine code
```

Key design choices:
* **Buffer-per-node ABI:** `void run(float** buffers)` indexes directly by graph node ID so the interpreter and JIT share identical seeded input layouts.
* **Fusion rules:** Absorbs single-use, same-shape producers into the consumer loop nest (at most one `MatMul` per group, never absorbing `MatMul` operands or declared outputs) and inlines non-output `Const` nodes as `ConstantFP` immediates.
* **Pointer safety:** Kernels are marked `noinline` (so `--emit-llvm` stays readable and fusion visibly collapses kernels) with `noalias` on deduplicated external pointer parameters (so expressions like `x - x` or `relu(A @ A + A)` never violate `noalias`).
* **Strict IEEE-754 order:** No fast-math by default; `relu` lowers to `fcmp ogt 0.0` + `select` (flushing `-0.0` to `+0.0`). Every JIT mode matches the reference interpreter bit-for-bit (`max_abs_err = 0`) across all tests.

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
* `input name[d1]` (1D) or `input name[d1, d2]` (2D)
* Single-assignment statements `name = expr` (no self-reference)
* One or more unique `output name` declarations
* `#` comments, parentheses, numeric literals (including unary `-` on literals)
* Elementwise `+`, `-`, `*` (exact shape match or scalar broadcasting)
* Matrix multiply `@` (`[M, K] @ [K] -> [M]` and `[M, K] @ [K, N] -> [M, N]`)
* Activation `relu(expr)` (shape-preserving)

## Build and Test

Requires CMake 3.20+, a C++17 compiler, Ninja (optional), and LLVM 18 development packages.

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

This builds `tensorc` (plus the M0 `smoke` test binary) and runs the end-to-end CLI regression suite (`tests/test_cli.sh`, 23 checks covering diagnostics, exact math, vectorization, fusion boundaries, aliasing, `--verify`, and `--bench`).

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
| `--verify` | Compare JIT outputs against the C++ reference interpreter (`tol = 1e-5`) |
| `--bench` | Warm up and benchmark all 4 execution modes on identical seeded inputs |
| `--iters N` | Timed iterations for `--bench` (default: `50`) |
| `--seed N` | Deterministic RNG seed for `[-1, 1)` float32 inputs (default: `42`) |

Common commands:

```bash
./build/tensorc examples/mlp.tc --emit-graph --emit-llvm --verify --seed 42
./build/tensorc examples/mlp.tc --bench --iters 50 --seed 42
./build/tensorc examples/elemwise_chain.tc --bench --iters 30 --seed 42
```

## Benchmarks

Measured with a `Release` build (`-O3 -DNDEBUG`), LLVM 18.1.3, GCC 13.3.0, WSL2 Ubuntu 24.04.1 LTS (Intel i7-12700H, 16 GB RAM), `warmup=5`, `seed=42`. Every row passed verification with `MaxErr = 0`.

### `examples/mlp.tc` (`[512, 784] @ [784] + [512] -> relu`, 50 iters)

| Mode | Kernels | Median (us) | Min (us) | vs interp | vs O2-unfused | MaxErr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `interpreter` | 3 | 219.5 | 208.8 | 1.00x | 0.99x | 0 |
| `jit (no-opt, no-fuse)` | 3 | 1703.8 | 1649.3 | 0.13x | 0.13x | 0 |
| `jit (O2, no-fuse)` | 3 | 217.2 | 215.5 | 1.01x | 1.00x | 0 |
| `jit (O2, fused)` | 1 | 217.9 | 217.5 | 1.01x | 1.00x | 0 |

Compute-bound: LLVM `O2` unrolls the inner `k` loop 14x and matches the GCC `-O3` interpreter (~7.8x faster than JIT `-O0`). Fusion removes 2 kernels, while the 2 KB intermediate already resides in L1 cache.

### `examples/elemwise_chain.tc` (`relu((a + b) * 2.0 - 0.5)` on 1M floats, 30 iters)

| Mode | Kernels | Median (us) | Min (us) | vs interp | vs O2-unfused | MaxErr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `interpreter` | 6 | 2447.8 | 2060.9 | 1.00x | 0.62x | 0 |
| `jit (no-opt, no-fuse)` | 6 | 4918.7 | 4833.2 | 0.50x | 0.31x | 0 |
| `jit (O2, no-fuse)` | 6 | 1519.9 | 1342.2 | 1.61x | 1.00x | 0 |
| `jit (O2, fused)` | 1 | 316.3 | 272.0 | 7.74x | 4.81x | 0 |

Memory-bandwidth-bound: unfused `O2` materializes three 4 MB intermediates in memory across 6 kernels; fusion collapses the entire chain into a single AVX2-vectorized loop (`<8 x float>`), cutting runtime **4.81x** vs. unfused `O2` and **7.74x** vs. the `-O3` interpreter.

## Limitations & Possible Extensions

* **Scalar `MatMul` reduction order:** Without fast-math (`reassoc`/`contract`), `O2` cannot vectorize or emit FMA reductions in `MatMul`. Adding an opt-in `--fast-math` flag would allow horizontal SIMD reductions and FMA.
* **No loop tiling / packing:** Large 2D@2D `MatMul` runs naive `i-j-k` order; cache blocking / `i-k-j` reordering would improve locality on larger matrices.
* **No buffer reuse / dead-node elimination:** `allocate_buffers()` still allocates one buffer per graph node even for intermediates eliminated by fusion.
* **Static shapes & float32 only:** Dimensions are fixed at compile time; no rank-3+ broadcasting or dynamic batch sizes yet.