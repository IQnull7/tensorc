#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "usage: $0 <tensorc-binary> <examples-dir>" >&2
    exit 2
fi

BIN="$1"
EXAMPLES="$2"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

PASS=0

fail() {
    echo "FAIL: $1" >&2
    exit 1
}

pass() {
    PASS=$((PASS + 1))
    echo "PASS: $1"
}

assert_contains() {
    local name="$1"
    local haystack="$2"
    local needle="$3"
    if ! printf '%s\n' "$haystack" | grep -Fq -- "$needle"; then
        echo "--- actual output ---" >&2
        printf '%s\n' "$haystack" >&2
        echo "---------------------" >&2
        fail "$name (expected to contain: $needle)"
    fi
}

assert_not_contains() {
    local name="$1"
    local haystack="$2"
    local needle="$3"
    if printf '%s\n' "$haystack" | grep -Fq -- "$needle"; then
        fail "$name (unexpectedly contained: $needle)"
    fi
}

assert_eq() {
    local name="$1"
    local actual="$2"
    local expected="$3"
    if [ "$actual" != "$expected" ]; then
        fail "$name (expected '$expected', got '$actual')"
    fi
}

assert_fails_with() {
    local name="$1"
    local expected="$2"
    shift 2
    local out
    set +e
    out="$("$@" 2>&1)"
    local rc=$?
    set -e
    if [ "$rc" -eq 0 ]; then
        fail "$name (expected non-zero exit code)"
    fi
    assert_contains "$name" "$out" "$expected"
    pass "$name"
}

# 1. examples/mlp.tc across default (O2+fused), --no-opt, and --no-fuse
out="$("$BIN" "$EXAMPLES/mlp.tc" --emit-graph --verify --seed 42)"
assert_contains "mlp fusion plan" "$out" "Fusion plan: 1 kernel(s), 2 intermediate(s) eliminated"
assert_contains "mlp fused verify" "$out" "VERIFY PASS: y (max_abs_err=0,"
pass "mlp.tc default (O2, fused)"

out="$("$BIN" "$EXAMPLES/mlp.tc" --no-opt --verify --seed 42)"
assert_contains "mlp no-opt verify" "$out" "VERIFY PASS: y (max_abs_err=0,"
pass "mlp.tc --no-opt"

out="$("$BIN" "$EXAMPLES/mlp.tc" --no-fuse --verify --seed 42)"
assert_contains "mlp no-fuse verify" "$out" "VERIFY PASS: y (max_abs_err=0,"
pass "mlp.tc --no-fuse"

# 2. IR kernel counts and vectorization checks
ir_fused="$("$BIN" "$EXAMPLES/mlp.tc" --emit-llvm)"
ir_unfused="$("$BIN" "$EXAMPLES/mlp.tc" --no-fuse --emit-llvm)"
ir_unfused_noopt="$("$BIN" "$EXAMPLES/mlp.tc" --no-fuse --no-opt --emit-llvm)"
assert_eq "mlp fused kernel count" "$(printf '%s\n' "$ir_fused" | grep -c '^define void @k_' || true)" "1"
assert_eq "mlp unfused kernel count" "$(printf '%s\n' "$ir_unfused" | grep -c '^define void @k_' || true)" "3"
# Check vector ops rather than 'vector.body:' because AVX-512 runners can fully unroll trip count 512.
if ! printf '%s\n' "$ir_unfused" | grep -Eq 'fadd <[0-9]+ x float>'; then
    fail "mlp O2 unfused expected vectorized fadd (<N x float>)"
fi
if ! printf '%s\n' "$ir_unfused" | grep -Eq 'fcmp ogt <[0-9]+ x float>'; then
    fail "mlp O2 unfused expected vectorized relu fcmp (<N x float>)"
fi
assert_eq "mlp no-opt unfused vector op count" "$(printf '%s\n' "$ir_unfused_noopt" | grep -cE '<[0-9]+ x float>' || true)" "0"
pass "mlp.tc kernel counts and vectorization"

# 3. examples/elemwise_chain.tc (fusion + const inlining + vectorization)
out="$("$BIN" "$EXAMPLES/elemwise_chain.tc" --emit-graph --verify --seed 42)"
assert_contains "elemwise fusion plan" "$out" "Fusion plan: 1 kernel(s), 3 intermediate(s) eliminated, 2 const(s) inlined"
assert_contains "elemwise verify" "$out" "VERIFY PASS: y (max_abs_err=0,"
ir_ew="$("$BIN" "$EXAMPLES/elemwise_chain.tc" --emit-llvm)"
assert_eq "elemwise kernel count" "$(printf '%s\n' "$ir_ew" | grep -c '^define void @k_' || true)" "1"
assert_eq "elemwise vector.body count" "$(printf '%s\n' "$ir_ew" | grep -c '^vector.body:' || true)" "1"
pass "elemwise_chain.tc fusion and vectorization"

# 4. Exact identity math (broadcast, -, *, +, relu)
cat > "$TMPDIR/ew_math.tc" <<'EOF'
input x[4]
a = (x - x) * 5 + 3
b = relu(x * 0 - 2.5)
output a
output b
EOF
out="$("$BIN" "$TMPDIR/ew_math.tc" --verify --seed 7)"
assert_contains "ew_math a" "$out" "Output a [4]: [3, 3, 3, 3]"
assert_contains "ew_math b" "$out" "Output b [4]: [0, 0, 0, 0]"
assert_contains "ew_math verify a" "$out" "VERIFY PASS: a (max_abs_err=0,"
assert_contains "ew_math verify b" "$out" "VERIFY PASS: b (max_abs_err=0,"
pass "exact elementwise math"

# 5. Exact MatMul math (2D@2D and 2D@1D)
cat > "$TMPDIR/mm_math.tc" <<'EOF'
input A[2,3]
input B[3,4]
input x[3]
A1 = A * 0 + 1
B1 = B * 0 + 2
x1 = x * 0 + 3
C = A1 @ B1
v = A1 @ x1
output C
output v
EOF
out="$("$BIN" "$TMPDIR/mm_math.tc" --verify --seed 7)"
assert_contains "mm_math C" "$out" "Output C [2, 4]: [6, 6, 6, 6, 6, 6, 6, 6]"
assert_contains "mm_math v" "$out" "Output v [2]: [9, 9]"
assert_contains "mm_math verify C" "$out" "VERIFY PASS: C (max_abs_err=0,"
assert_contains "mm_math verify v" "$out" "VERIFY PASS: v (max_abs_err=0,"
pass "exact matmul math (2D@2D and 2D@1D)"

# 6. Scalar-only program
cat > "$TMPDIR/scalar.tc" <<'EOF'
a = 3.0 * 4.0 - 1.5
b = relu(2.0 - 5.0)
output a
output b
EOF
out="$("$BIN" "$TMPDIR/scalar.tc" --verify)"
assert_contains "scalar a" "$out" "Output a scalar: [10.5]"
assert_contains "scalar b" "$out" "Output b scalar: [0]"
assert_contains "scalar verify a" "$out" "VERIFY PASS: a (max_abs_err=0,"
assert_contains "scalar verify b" "$out" "VERIFY PASS: b (max_abs_err=0,"
pass "scalar-only program"

# 7. Duplicate operand noalias deduplication (x - x)
cat > "$TMPDIR/dup_op.tc" <<'EOF'
input x[4]
y = x - x
output y
EOF
ir_dup="$("$BIN" "$TMPDIR/dup_op.tc" --emit-llvm)"
if ! printf '%s\n' "$ir_dup" | grep -Eq '^define void @k_[^ (]+\(ptr [^,]+, ptr [^,)]+\)'; then
    fail "dup_op expected exactly 2 pointer parameters"
fi
out="$("$BIN" "$TMPDIR/dup_op.tc" --verify --seed 7)"
assert_contains "dup_op verify" "$out" "VERIFY PASS: y (max_abs_err=0,"
pass "duplicate operand noalias dedup (x - x)"

# 8. Odd-dim 2D@2D MatMul + bias + relu fusion
cat > "$TMPDIR/mm2d_fuse.tc" <<'EOF'
input A[5,7]
input B[7,9]
input C[5,9]
Y = relu(A @ B + C)
output Y
EOF
out="$("$BIN" "$TMPDIR/mm2d_fuse.tc" --emit-graph --verify --seed 17)"
assert_contains "mm2d fusion" "$out" "Fusion plan: 1 kernel(s), 2 intermediate(s) eliminated"
assert_contains "mm2d verify" "$out" "VERIFY PASS: Y (max_abs_err=0,"
pass "odd-dim 2D@2D matmul epilogue fusion"

# 9. Repeated external operand in fused MatMul (relu(A @ A + A))
cat > "$TMPDIR/mm_alias.tc" <<'EOF'
input A[4,4]
B = relu(A @ A + A)
output B
EOF
ir_alias="$("$BIN" "$TMPDIR/mm_alias.tc" --emit-llvm)"
if ! printf '%s\n' "$ir_alias" | grep -Eq '^define void @k_fused_matmul_add_relu_3\(ptr [^,]+, ptr [^,)]+\)'; then
    fail "mm_alias expected exactly 2 pointer parameters"
fi
out="$("$BIN" "$TMPDIR/mm_alias.tc" --verify --seed 9)"
assert_contains "mm_alias verify" "$out" "VERIFY PASS: B (max_abs_err=0,"
pass "repeated ext operand aliasing (relu(A @ A + A))"

# 10. Fusion boundaries (multi-use, intermediate output, consecutive matmuls)
cat > "$TMPDIR/b_multi.tc" <<'EOF'
input x[4]
t = x + 1.0
a = t * 2.0
b = relu(t)
output a
output b
EOF
out="$("$BIN" "$TMPDIR/b_multi.tc" --emit-graph --verify --seed 5)"
assert_contains "multi-use boundary" "$out" "Fusion plan: 3 kernel(s), 0 intermediate(s) eliminated, 2 const(s) inlined"
assert_contains "multi-use verify a" "$out" "VERIFY PASS: a (max_abs_err=0,"
assert_contains "multi-use verify b" "$out" "VERIFY PASS: b (max_abs_err=0,"
pass "fusion boundary: multi-use node"

cat > "$TMPDIR/b_inter.tc" <<'EOF'
input x[4]
t = x + 1.0
y = relu(t)
output t
output y
EOF
out="$("$BIN" "$TMPDIR/b_inter.tc" --emit-graph --verify --seed 5)"
assert_contains "intermediate output boundary" "$out" "Fusion plan: 2 kernel(s), 0 intermediate(s) eliminated, 1 const(s) inlined"
assert_contains "intermediate verify t" "$out" "VERIFY PASS: t (max_abs_err=0,"
assert_contains "intermediate verify y" "$out" "VERIFY PASS: y (max_abs_err=0,"
pass "fusion boundary: intermediate output"

cat > "$TMPDIR/b_2mm.tc" <<'EOF'
input A[2,3]
input B[3,4]
input C[4,5]
Y = (A @ B) @ C
output Y
EOF
out="$("$BIN" "$TMPDIR/b_2mm.tc" --emit-graph --verify --seed 11)"
assert_contains "consecutive matmul boundary" "$out" "Fusion plan: 2 kernel(s), 0 intermediate(s) eliminated"
assert_contains "consecutive matmul verify" "$out" "VERIFY PASS: Y (max_abs_err=0,"
pass "fusion boundary: consecutive matmuls"

# 11. --bench smoke test
out="$("$BIN" "$EXAMPLES/mlp.tc" --bench --iters 3 --seed 42)"
assert_contains "bench header" "$out" "jit (O2, fused)"
assert_not_contains "bench no fail" "$out" "FAIL"
pass "--bench smoke test"

# 12. Semantic, shape, and CLI error diagnostics
printf 'input x[4]\ny = x + z\noutput y\n' > "$TMPDIR/e_unk.tc"
assert_fails_with "error: unknown name" ":2:9: error: unknown name 'z'" "$BIN" "$TMPDIR/e_unk.tc"

printf 'input x[4]\ny = x + 1\ny = x + 2\noutput y\n' > "$TMPDIR/e_dup.tc"
assert_fails_with "error: duplicate assign" ":3:1: error: name 'y' is already assigned" "$BIN" "$TMPDIR/e_dup.tc"

printf 'input x[4]\ny = y + 1\noutput y\n' > "$TMPDIR/e_self.tc"
assert_fails_with "error: self-reference" ":2:5: error: unknown name 'y'" "$BIN" "$TMPDIR/e_self.tc"

printf 'input a[4]\ninput b[5]\nc = a + b\noutput c\n' > "$TMPDIR/e_ew.tc"
assert_fails_with "error: elementwise mismatch" ":3:7: error: elementwise shape mismatch: [4] vs [5]" "$BIN" "$TMPDIR/e_ew.tc"

printf 'input W[4,3]\ninput x[5]\ny = W @ x\noutput y\n' > "$TMPDIR/e_mm.tc"
assert_fails_with "error: matmul mismatch" ":3:7: error: matmul inner dimension mismatch: [4, 3] @ [5]" "$BIN" "$TMPDIR/e_mm.tc"

printf 'input x[4]\noutput missing\n' > "$TMPDIR/e_out.tc"
assert_fails_with "error: unknown output" ":2:1: error: unknown output name 'missing'" "$BIN" "$TMPDIR/e_out.tc"

assert_fails_with "error: invalid --seed" "error: invalid --seed value (expected non-negative integer): abc" "$BIN" "$EXAMPLES/mlp.tc" --seed abc
assert_fails_with "error: invalid --iters 0" "error: --iters must be at least 1" "$BIN" "$EXAMPLES/mlp.tc" --iters 0

# 13. Size-1 and rank edge cases
cat > "$TMPDIR/edge_add1.tc" <<'EOF'
input a[1]
input b[1]
c = a + b
output c
EOF
out="$("$BIN" "$TMPDIR/edge_add1.tc" --verify --seed 13)"
assert_contains "edge [1]+[1] verify" "$out" "VERIFY PASS: c (max_abs_err=0,"
pass "edge case: [1] + [1]"

cat > "$TMPDIR/edge_mm1.tc" <<'EOF'
input W[1,1]
input x[1]
y = W @ x
output y
EOF
out="$("$BIN" "$TMPDIR/edge_mm1.tc" --verify --seed 13)"
assert_contains "edge [1,1]@[1] verify" "$out" "VERIFY PASS: y (max_abs_err=0,"
pass "edge case: [1,1] @ [1]"

printf 'input a[1]\ninput b[4]\nc = a + b\noutput c\n' > "$TMPDIR/e_no_bcast.tc"
assert_fails_with "error: [1] + [4] rejected" ":3:7: error: elementwise shape mismatch: [1] vs [4]" "$BIN" "$TMPDIR/e_no_bcast.tc"

printf 'input a[4]\ninput b[4]\nc = a @ b\noutput c\n' > "$TMPDIR/e_vec_mm.tc"
assert_fails_with "error: vector @ vector rejected" ":3:7: error: matmul '@' expects [M, K] @ [K] or [M, K] @ [K, N], got [4] @ [4]" "$BIN" "$TMPDIR/e_vec_mm.tc"

echo "All $PASS CLI tests passed."