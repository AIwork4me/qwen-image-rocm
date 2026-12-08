# Q30 Upstream Contribution Candidates (AMD ROCm Math Libraries)

No third-party issue/PR was filed. This is an evidence package for the library
owners. It separates **reproduced facts** from **hypotheses**.

## A. Reproduced fact — gfx1100 BF16 TN exact-substitution gap

- Hardware: AMD Radeon PRO W7900 48GB, gfx1100, 48 CU, 48 GiB, `0000:23:00.0`.
- Stack: ROCm 7.2.4, rocBLAS 5.2.0.70204, hipBLASLt 1.2.2.70204,
  PyTorch 2.10.0+rocm7.2.4, HIP 7.2.53211.
- Problem: `Y = X W^T` with M ∈ {4096, 6912, 8160, 12288, 16512}, N=4096 / 24576,
  K=4096 / 12288, BF16 inputs, FP32 compute, BF16 output, alpha=1, beta=0.
- Result: 15 core shapes, up to 128 deduplicated direct hipBLASLt TN algorithms,
  3,200 candidate entries (1,391 executed), **0 raw-byte EXACT survivors** against the stock
  rocBLAS/Tensile reference. All candidates are numerically close
  (`max_abs` = 0.015625–1.0, output-magnitude dependent, ~1 BF16 ulp), i.e. this
  is a legal reduction-order difference, not a correctness bug.
- This is retrospective data from the first Q30 harness. The corrected harness
  (`cross_library.cpp`) must re-run after the GPU reset to make it a clean
  controlled result and to add rocBLAS `get_solutions` (negative Tensile and
  positive hipBLASLt) requalification.

### Why it matters

Workloads that require byte-identical replacement of a highly optimized
rocBLAS/Tensile solution cannot simply substitute a hipBLASLt kernel. The
algorithm inventory should expose whether any candidate shares the reference
reduction order, and the performance of the fastest non-exact candidate should
be reported so users can see the exactness/performance trade-off.

## B. Reproduced fact — gfx1100 default backend

`handle.hpp::isDefaultHipBLASLtArch()` returns true only for gfx1200/gfx1201/gfx950.
gfx1100 defaults to Tensile. Positive rocBLAS solution indices select
hipBLASLt only when the hipBLASLt path is active (`ROCBLAS_USE_HIPBLASLT=1` or
an explicit architecture default). Cross-library automation must key on the
actual descriptor, not the sign of an ID alone.

## C. Research hypothesis — TN/NN layout opportunity

Pre-transposing the fixed BF16 weights and using the NN path may access a
different kernel family. The old Q30 NN measurement is invalid and is retracted;
no performance or exactness claim is made. The corrected descriptor is:

- `A = W' (K,N)` row-major, `matA(N,K,N)`, `opA=N`;
- `B = X (M,K)` row-major, `matB(K,M,K)`, `opB=N`;
- `C/D = (N,M)` column-major, `ldc=N`.

Any future claim must include prepack cost, extra residency (QKV +3 GiB,
MLP +9 GiB) and a break-even invocation count.

## D. Research hypothesis — shared-Tile TN kernel

If a TN kernel family can preserve the Tensile reduction order while using a
different tile, it could be both bitwise-exact and faster. The current search
did not establish this. The corrected harness enumerates both direct
hipBLASLt and rocBLAS solution indices and compares on the GPU.

## E. Not a bug

The following are explicitly **not** claimed as AMD bugs:

- one-ulp differences between valid BF16 kernels with different reduction order;
- the QIR2.1 provenance gaps (our selection ledger issue);
- the old NN failure (our descriptor bug);
- the W7900 compute-queue wedge (our OOB write; host reset required).

## F. Reproduction package

- `bench/qir_kernel_21/q30/cross_library.cpp` — corrected harness, `--preflight`.
- `bench/qir_kernel_21/q30/layout_oracle.py` — CPU FP64 descriptor proof.
- `bench/qir_kernel_21/q30/retrospective.py` — parses the retained TN screen.
- `bench/results/qir-kernel-2.1/q30-hipblaslt/RETROSPECTIVE_Q30_TN.csv` — per-shape candidates/EXACT.
- `bench/results/qir-kernel-2.1/q30-hipblaslt/EXACT_SOLUTION_PROVENANCE_MATRIX.csv` — selection ledger reconciliation.
- Corpus: `M*_N*_K*_{tn,nn}_ws512_rand` under `/work/qir21/q30/cases`
  (not uploaded; contains model-derived weights). Reproduce from the public
  Qwen-Image 2.1 BF16 safetensors key + seed `20261208`; SHA256 in each
  `meta.json`. Large raw artifacts are `RAW_ARTIFACT_NOT_RETAINED` outside the
  lab host; hashes and regeneration scripts are retained.

## G. Suggested upstream follow-up

1. For the 15 real shapes, publish a heuristic table that includes the fastest
   exact-substitution candidate (same reduction order) and the fastest overall
   candidate, with workspace.
2. Add a documented way to query whether a hipBLASLt solution is bitwise
   compatible with a given rocBLAS/Tensile solution family (or clearly state
   that it is not guaranteed).
3. Ensure `gfx1100` users can enumerate the positive hipBLASLt solutions through
   rocBLAS without a global env switch, or document the required opt-in.

No performance claim is made until the fresh GPU run is complete.
