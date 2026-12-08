# Upstream contribution candidates (AMD ROCm math libraries)

## Established by source (not a hypothesis)

- rocBLAS 5.2.0 / ROCm 7.2.4 encodes Tensile solutions as negative IDs
  (`-(idx+1)-10`) and hipBLASLt solutions as positive IDs (`idx+1`).
- gfx1100 is **not** in `isDefaultHipBLASLtArch()` (only gfx1200/1201/950);
  with no `ROCBLAS_USE_HIPBLASLT` env, W7900 default GEMM uses Tensile.
- PyTorch TunableOp registers both `Gemm_Rocblas_<id>` and
  `Gemm_Hipblaslt_<algo_index>` for BF16 TN; negative IDs therefore select
  Tensile, positive IDs select hipBLASLt through rocBLAS.

## Candidate 1 — architecture-specific heuristic gap

If Q30 shows hipBLASLt beating the shipped Tensile EXACT on real BF16 shapes,
the minimal upstream request is a per-architecture/per-shape heuristic update
(or an opt-in mode) for gfx1100. Reproducer: `bench/qir_kernel_21/q30/`
(shape inventory, raw BF16 inputs, reference, candidate enumeration, exactness
and timing receipts).

## Candidate 2 — QIR cross-library selection evidence

The Q30 ledger records, per shape, the full candidate set, exact survivors,
kernel names, workspace and the selected winner. This can be attached to an
AMD issue as a real-workload selection miss/confirmation rather than a
synthetic microbenchmark.

## Candidate 3 — NN layout coverage

If pre-transposed NN BF16 kernels are materially faster than TN, the request
is a TensorLayout/descriptor-aware selection path that does not require the
caller to duplicate or repack weights manually. Q30 records the one-time
prepack cost and workspace.

## Not claimed

- These are not library bugs; different legal reduction orders can produce
  different BF16 bits.
- No upstream PR/issue will be opened without owner authorization.
- No latest-ROCm physical comparison was run; the environment was frozen.
