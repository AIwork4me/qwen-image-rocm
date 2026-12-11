# Actual GEMM Dispatch Oracle — Design and Evidence Chain

Mission: QIR-GPU-REQUAL-1.0 · Work package G01

## Problem

The previous Health Check could prove that the CSV loaded, that the numerical
self-test passed, and that a faster kernel was observed. None of these prove
that the actual GEMM call used the solution id named in the delivered table.
Stock PyTorch is numerically identical on EXACT shapes, so equality alone can
never distinguish a hit from a fallback.

## Mechanism

`delivery/qir-kernel-2.1/tools/dispatch_oracle/libqir_dispatch_oracle.so` is a
Linux `LD_PRELOAD` interposer for `rocblas_gemm_ex` and
`rocblas_gemm_strided_batched_ex`.

PyTorch TunableOp's rocBLAS callable passes the parsed solution id through the
public `rocblas_gemm_ex(..., algo, solution_index, flags)` API
(`aten/src/ATen/cuda/tunable/GemmRocblas.h`, PyTorch commit
`3d3aa833db84eed6b7f5595cb5f162c2f78300a4`). The interposer records, for every
call:

- process/thread id and monotonic timing,
- transA/transB, m, n, k, lda/ldb/ldc,
- data and compute types,
- `algo` and `solution_index`,
- return code.

It never changes the call. `dlsym(RTLD_NEXT, ...)` is tried first; because ROCm
may load rocBLAS with `RTLD_LOCAL`, the oracle falls back to
`dlopen("librocblas.so.5", RTLD_NOW | RTLD_NOLOAD)` and resolves the same
loaded object.

Build (reproducible, no ROCm link dependency):

```bash
cd delivery/qir-kernel-2.1/tools/dispatch_oracle
cc -shared -fPIC -O2 -Wall -Wextra -o libqir_dispatch_oracle.so \
   qir_dispatch_oracle.c -ldl
```

## Isolated probe

`health_check.py --mode physical` does not trust the parent process. It spawns
`health_check.py --mode dispatch_probe` in a fresh Python process with
`LD_PRELOAD` set and a per-run trace path (`src/dispatch_oracle.py`).

The probe:

1. disables TunableOp and computes stock references,
2. writes a `stock_refs_done` marker into the trace,
3. activates the frozen table through the normal four-layer guards,
4. writes `activation_done`,
5. runs a qualified `4096x4096x4096` GEMM and an unregistered
   `12345x37x37` GEMM,
6. writes `explicit_dispatch_done` with raw-byte hashes.

The evaluator requires, in the post-activation segment:

- every `4096³` call carries `algo=1` and `solution_index=-1140856068`
  (the id parsed from the delivered CSV),
- the unregistered shape carries `algo=0` and `solution_index=0`,
- both outputs are raw-byte equal to the pre-activation stock references,
- all values are finite.

Missing trace, malformed JSON, a missing marker, a stale/foreign tag, a stock
call on a qualified shape, a wrong solution id, or a non-stock unknown shape
all produce `NOT_ESTABLISHED` or `REJECTED`; none produce PASS.

## Mutation controls

`campaign/qir-gpu-requal-1.0/g01_mutations.py` records:

| Control | Expected | Observed |
|---|---|---|
| M01 real table | ESTABLISHED | ESTABLISHED |
| M02 table loads but target shape has no entry → stock | reject | REJECTED (`explicit_solution_not_observed`) |
| M03 wrong explicit solution id | reject | REJECTED (`explicit_solution_not_observed`) |
| M04 validator mismatch | reject | NOT_ESTABLISHED (activation failed) |
| M05 missing CSV | reject | NOT_ESTABLISHED (activation failed) |
| M06 empty trace | reject | NOT_ESTABLISHED (`trace_empty`) |
| M07 missing explicit marker | reject | NOT_ESTABLISHED |
| M08 numerical mismatch flag | reject | REJECTED (`numerical_mismatch`) |
| M09 stock instead of explicit | reject | REJECTED (`explicit_solution_not_observed`) |
| M10 unknown shape not stock | reject | REJECTED (`unknown_shape_not_stock`) |

No control produced an unexpected PASS.

## Limits

- The oracle proves the rocBLAS API selector; it does not query the rocBLAS
  workspace size. Workspace remains `NOT_OBSERVED` in G01 receipts.
- The oracle is Linux x86_64 and is a QA instrument, not a runtime dependency.
- `solution_index` is valid only for the matching TunableOp validators; a
  different ROCm/torch library must be requalified, not reused.
