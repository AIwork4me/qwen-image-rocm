# LT01.3 / LT03 — TN / NN layout correctness

## Independent oracle

A CPU FP64 oracle is used on small asymmetric matrices (`M=7, N=5, K=3`).
The test rejects:

- a deliberately wrong transpose (`C = W X^T` instead of `X W^T`);
- a wrong leading dimension;
- a wrong input shape.

The C++ harness itself compares every candidate against a reference produced by
PyTorch **stock BF16** on the same raw tensors. The small-shape smoke case
(`128x128x128`, random BF16 weight) must show
`rocblas.stock_bitwise=true` before the full matrix is trusted.

## Descriptor mapping

TN (model default, `Y = X W^T`, `X` MxK, `W` NxK):

- hipBLASLt column-major: `C_cm(N,M) = W_cm(K,N)^T * X_cm(K,M)`;
- `opA=T` on `W`, `opB=N` on `X`;
- `lda=ldb=K`, `ldc=N`.

NN (pre-transposed weight, `W' = W^T`, KxN):

- `opA=N` on `W'` stored KxN = column-major NxK, `ld=K`;
- `opB=T` on `X` stored MxK = column-major KxM, `ld=K`;
- output `C_cm(N,M)`, `ldc=N`.

The pre-transpose is a pure BF16 bit copy (`W' = W.t().contiguous()`); it is
not a requantization. The source weight identity/hash is recorded per case in
`meta.json`.

## Results

Filled from `bench/results/qir-kernel-2.1/q30-hipblaslt/` after the GPU run.
Any NN candidate that is not raw-byte equal to the TN stock reference is
rejected even if it is faster.
