# LT01.2 / LT03 — TN / NN Layout Correctness (Corrected)

**GPU execution:** `BLOCKED` (compute queue wedge; see `LT_GPU_WEDGE_RCA.md`).
**CPU FP64 oracle:** PASS (`LT_LAYOUT_ORACLE.json`).

## 1. The old NN mapping was wrong

The first Q30 report used this NN mapping:

- `matA(N,K)`, `opA=N` on `W'` (K×N row-major);
- `matB(K,M)`, `opB=T` on `X` (M×K row-major).

`opB=T` turns the B operand into `M×K`; multiplying by `W(N×K)` is invalid
unless `K==M`. For square shapes it computes a different product (`W·X`, not
`W·X^T`). The saved first-run outputs have `max_abs` 34.19–70.0. The old
`NN_FASTER_BUT_NOT_BITWISE`/1.569× claim is **RETRACTED**.

The old C++ harness also ran the rocBLAS "exact" arm with
`rocblas_gemm_algo_standard`, which ignores `solution_index`; the 2.60–2.67 ms
baseline is the default solution, not `Gemm_Rocblas_-1140856068`.

## 2. Correct descriptor algebra

Model: `Y = X W^T`, `X` (M,K), `W` (N,K), BF16 inputs, FP32 compute, BF16 out.

The library result is a column-major `N×M` matrix; its bytes are the row-major
`M×N` tensor `Y`.

### TN (original model layout)

| Operand | Buffer | Column-major view | op | ld |
|---|---|---|---|---|
| A | `W(N,K)` row-major | `K×N` | T | `lda=K` |
| B | `X(M,K)` row-major | `K×M` | N | `ldb=K` |
| C/D | compact `Y` bytes | `N×M` | - | `ldc=N` |

### NN (pre-transposed `W' = W^T`, `(K,N)` row-major)

| Operand | Buffer | Column-major view | op | ld |
|---|---|---|---|---|
| A | `W'(K,N)` row-major | `N×K` | N | `lda=N` |
| B | `X(M,K)` row-major | `K×M` | N | `ldb=K` |
| C/D | compact `Y` bytes | `N×M` | - | `ldc=N` |

The CPU oracle implements both with FP64 accumulation over BF16 operands and
gets `max_rel_err = 0` for square and non-square cases. A wrong transpose, a
wrong leading dimension, a stale (non-transposed) weight and a wrong BF16→FP16
dtype are detected. The old `ldc=M` bug is also detected:
with `M=17, N=13, ldc=17`, the column-major `13×17` output needs 289 elements
but the compact allocation is 221 — 68 elements out of bounds. That OOB write
is what wedged the W7900 compute queue.

## 3. Weight identity

The pre-transpose and QKV concat are pure BF16 bit copies; the CPU oracle
records SHA256 equality for the three QKV segments (`BF16_FUSED_QKV_CPU_ORACLE.json`).
No requantization is performed.

## 4. Retained TN result

The retrospective TN screen (first harness) is retained only for the numerical
question "does any direct hipBLASLt TN kernel equal the stock reference bytes?"
It found **0 exact survivors** in up to 128 candidates per shape, with
`max_abs` 0.015625–1.0 (about one BF16 ulp). It is not a fresh controlled A/B
and does not include a rocBLAS solution-index requalification.

## 5. What must be re-run

After the GPU reset:

1. `cross_library --preflight` (TN and NN);
2. `--layout-check` on small asymmetric matrices;
3. TN/NN direct hipBLASLt + rocBLAS `get_solutions` with ABBA 10 warmup +
   30 timed and a second process;
4. compare every candidate to the **stock** reference bytes and to the QIR2.1
   exact reference separately.

No NN performance claim is valid until that run completes.
