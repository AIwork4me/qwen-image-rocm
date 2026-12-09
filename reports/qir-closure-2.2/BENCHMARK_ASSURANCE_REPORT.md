# SC03 Cross-library Benchmark Assurance Report

## 1. Algorithm identity

The corrected harness records, for every candidate:

- source/backend (`rocblas_default`, `rocblas_solution_index`, `hipblaslt_ext`);
- requested solution / opaque algorithm;
- API return status;
- reported solution name, kernel name and workspace bytes where available;
- `actual_dispatch_established` only when the library reports a non-empty
  solution and kernel name.

For explicit rocBLAS solutions the harness uses
`rocblas_gemm_algo_solution_index`, not `algo_standard`. The output explicitly
marks `actual_solution_established=false` for the rocBLAS arm because the public
API does not expose the dispatched kernel. It does not claim an observed kernel
from a requested index.

Candidate identity now includes the full opaque `hipblasLtMatmulAlgo_t` bytes
plus name/workspace/source. Kernel name + workspace alone are not used as a
unique identity.

## 2. Failure handling

- `bench_rb()` returns failure on any warmup/run/event failure; failed samples
  are not added to the timing set.
- Final ABBA arms track executed/synchronized/valid and a failure reason.
  A failed arm is emitted as `valid=false` with `median_ms=-1`; it cannot win.
- Event create/record/sync/elapsed and initialize/run statuses are checked.
- The safe runner rejects results whose stock comparator/GEMM is not trustworthy.

Failure-injection matrix (8/8 detected):
`BENCHMARK_FAILURE_INJECTION_MATRIX.csv` covers harness failure, timeout,
missing result, invalid JSON, schema mismatch, stock comparator failure and
tampered input. No failed call becomes a low-latency sample.

## 3. Timing boundary

The output declares:

`rocblas_arms_kernel_only_events; hipblaslt_arms_include_algorithm_initialize_inside_events`

Each arm carries its own `timing_scope`. Therefore the current ABBA data must
not be described as a perfectly fair kernel-only A/B. A future runner can move
initialize outside the timed region after physical qualification; this round
records the limitation instead of hiding it.

## 4. Enumeration scope

The harness uses all-compatible plus heuristic enumeration, capped by the caller,
with full-algorithm-object deduplication. It does not claim exhaustive search.
For the retained retrospective TN screen: 3,200 candidate entries, 1,391
executed, 0 raw-byte EXACT; entries include repeated workspace/run records over
18 unique shapes (15 core + 3 extended). Candidate entries are not unique
algorithms.

## 5. Safe runner and legacy isolation

`q30_safe_runner.py`:

- never invokes the legacy `hipblaslt_exact` harness;
- runs descriptor preflight and `harness --preflight` before dispatch;
- verifies `meta.json` file hashes and exact lengths;
- checks exit code, validates result schema, writes results atomically;
- supports experiment IDs, resume, bounded timeout and optional worker stop;
- refuses to overwrite an existing completed result.

Legacy assets:

- `hipblaslt_exact_LEGACY_UNSAFE` is non-executable;
- source renamed `hipblaslt_exact_LEGACY_UNSAFE.cpp`;
- legacy `run_cross_library.py` exits unless `Q30_ALLOW_LEGACY_INVALID=1`;
- raw v1 data retained with `_SUPERSEDED` names.

## 6. Physical status

- L2 small-safe TN/NN `128x256x64` and `17x13x11`: PASS on real GPU.
- 4096³ diagnostic: harness ran, but stock rocBLAS default vs ad-hoc `torch.mm`
  reference was not bitwise. It is recorded as `EXECUTED_NOT_QUALIFIED`, not as
  a benchmark result.
- Corrected real-shape competition and cross-library A/B remain pending in
  `GPU_REQUALIFICATION_BACKLOG.md`.

Status: `CPU_ASSURANCE_PASS; L2_SMALL_SAFE_PHYSICAL_PASS; CORRECTED_REAL_SHAPE_BENCHMARK_NOT_RUN`.
