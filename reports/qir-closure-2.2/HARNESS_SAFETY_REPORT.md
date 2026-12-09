# SC01 GEMM Harness Safety Assurance Report

Source: `bench/qir_kernel_21/q30/cross_library.cpp`
Descriptor: `bench/qir_kernel_21/q30/gemm_descriptor.hpp`
CPU mirror: `bench/qir_kernel_21/q30/q30_descriptor.py`

## 1. Mandatory preflight

Every invocation now goes through `preflight()` before any HIP call:

- `main()` parses arguments strictly (unknown argument -> `ARG_REJECT`, exit 3);
- required input files are checked before GPU allocation when not `--preflight`;
- descriptor validation is mandatory even for `--layout-check`;
- `--preflight` is an additional CPU-only mode, not a prerequisite the user must
  remember to run separately;
- failure prints `PREFLIGHT_REJECT code=... message=...`, creates no stream, no
  buffer, no algorithm and returns exit 3.

Verified manually on the real binary (also encoded in
`HARNESS_SAFETY_TEST_MATRIX.csv`):

| Input | Result |
|---|---|
| TN `M=4096,N=24576,K=4096` | PREFLIGHT OK |
| NN `M=4096,N=4096,K=4096` | PREFLIGHT OK |
| `--mutate ldc_tokens` | reject `MUTATION_LDC_TOKENS` |
| `--mutate old_nn_opb_t` | reject `MUTATION_OLD_NN_OPB_T` |
| `M=0` | reject `NON_POSITIVE_DIM` |
| unknown `--bogus` | reject `UNKNOWN_ARGUMENT` |
| short input file | reject `FILE_SIZE_MISMATCH` |

## 2. Canonical descriptor

One `q30::Descriptor` is derived from a `ProblemSpec` and is the only source of:

- rocBLAS problem `m=N, n=M, k=K`;
- stored operand shapes and `lda/ldb/ldc`;
- op(A)/op(B) transpose flags;
- compact element counts, bytes and maximum accessed index;
- output capacity/extent checks;
- dtype/compute type and workspace budget.

TN and NN are the only supported descriptors. The old NN `opB=T` mutation and the
old `ldc=tokens` mutation are rejected explicitly rather than "fixed silently".

## 3. Checked size accounting

`gemm_descriptor.hpp` uses checked 64-bit/`__int128` multiplication and:

- rejects non-positive M/N/K and values beyond `rocblas_int`;
- checks `lda >= stored A rows`, `ldb >= stored B rows`, `ldc >= stored C rows`;
- checks op(A)/op(B) inner dimension equals K;
- computes the actual maximum index `(cols-1)*ld + (rows-1)` and requires the
  declared capacity to cover it;
- requires `C` to be compact (`ldc == N`, extent == `N*M`);
- checks exact input lengths via `std::filesystem::file_size` (activation
  `b_bytes`, weight `a_bytes`, reference `c_bytes`);
- caps each tensor at 16 GiB and workspace at 2 GiB.

The prior incident report's theoretical storage gap is **not** described as an
observed number of out-of-bounds elements. The harness rejects the descriptor
before dispatch; it does not rerun the invalid write.

## 4. CPU oracle and mutation tests

- Python descriptor mirror: 13/13 mutation/file cases detected.
- C++ host descriptor test: compiled with g++ and passed
  (`Q30_DESCRIPTOR_HOST_TESTS_PASSED`).
- Real GPU L2 small-safe:
  - `17x13x11` layout check: PASS;
  - TN `128x256x64`: stock/reference bitwise, repeatability bitwise;
  - NN `128x256x64`: stock/reference bitwise, repeatability bitwise.
- Receipt: `bench/results/qir-closure-2.2/gpu_l2_small_safe/GPU_L2_SMALL_SAFE_RECEIPT.json`.

## 5. API status and repeatability fixes

- `gpu_compare()` now checks allocation, init, launch, sync, three readbacks and
  free. Any failure returns `ok=false` with `error_stage/code/message`; callers
  cannot obtain EXACT from a failed comparison.
- The hipBLASLt repeatability test now creates a second Gemm object bound to
  `dD2`, executes it, checks initialize/run/sync and compares the two real
  outputs. It no longer compares a real output against an untouched zero buffer.
- The final ABBA arms record requested API mode, requested solution, executed,
  synchronized, valid, timing scope and failure reason. Failed arms are output as
  invalid and cannot participate in timing selection.

## 6. GPU safety contract and remaining work

The corrected harness was run in this environment under
`L0 CPU oracle -> L1 validation -> L2 small safe` with the real GPU. A 4096³
diagnostic smoke executed but is **not** qualified: the ad-hoc `torch.mm`
reference and the C++ stock rocBLAS default were not bitwise
(39929/16777216 elements differ, max_abs 0.5). This means the product stock
reference identity for L3 real shapes must be established before any real-shape
candidate competition, per `GPU_REQUALIFICATION_BACKLOG.md`.

Status: `L2_SMALL_SAFE_PHYSICAL_PASS; L3_REAL_SHAPE_REFERENCE_IDENTITY_NOT_ESTABLISHED`.
