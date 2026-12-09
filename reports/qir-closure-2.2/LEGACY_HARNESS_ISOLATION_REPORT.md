# Legacy Harness Isolation Report

## Retained for audit, not executable

| Asset | State |
|---|---|
| `bench/qir_kernel_21/q30/hipblaslt_exact_LEGACY_UNSAFE` | binary retained, execute bit removed |
| `bench/qir_kernel_21/q30/hipblaslt_exact_LEGACY_UNSAFE.cpp` | source retained for static audit |
| `bench/qir_kernel_21/q30/run_cross_library.py` | exits unless `Q30_ALLOW_LEGACY_INVALID=1` |
| `reports/qir-kernel-2.1/q30-hipblaslt/*_SUPERSEDED*` | historical v1 evidence retained |
| `bench/results/qir-kernel-2.1/q30-hipblaslt/*_SUPERSEDED*` | historical v1 raw data retained |

The binary is not part of the delivery package, not in the standard reproduction
path, and is not executable. Its source is marked with a legacy warning header.
The first-run NN data (`opB=T`) and the first-run "EXACT" timing arm
(`algo_standard` with a solution index) are invalid for new conclusions.

## Standard path

Only `cross_library.cpp` (mandatory preflight) plus `q30_safe_runner.py` are
supported for new Q30 evidence. The runner refuses to call the legacy harness.

## Why we did not "reproduce" the old error

The old invalid matrix descriptors are used only as CPU-side rejection tests,
never as real GPU dispatches. The W7900 queue-wedge incident is documented in
`reports/qir-kernel-2.1/q30-hipblaslt/LT_GPU_WEDGE_RCA.md`; this closure does not
repeat risky descriptors to obtain a cleaner error sample.
