# Q30 Retraction Notice — First-Run Evidence

The first Q30 report (commit `e6c0fad` / merge `878415c`) is partially
superseded. The raw files are retained; this notice explains exactly which
claims remain valid.

## Retracted

1. **`NN_FASTER_BUT_NOT_BITWISE` / `nn_speedup=1.569` / `nn_stock_ms=1.68517`.**
   The "NN" harness used `matA(N,K), matB(K,M)` with `opB=T`. The intended NN
   contraction is `W(N,K) * X^T(K,M)`. The old call contracts
   `W(N,K) * X(M,K)`, which is dimensionally invalid unless `K==M` and even then
   computes a different product. The saved outputs have `max_abs` 34.19–70.0;
   the CPU oracle (`LT_LAYOUT_ORACLE.json`) reproduces the defect. The 1.685 ms
   number is not an NN GEMM.
2. **The old "QIR2.1 EXACT" timing arm.** The C++ harness called
   `rocblas_gemm_ex(..., rocblas_gemm_algo_standard, solution_index, ...)`.
   `solution_index` is only honored with
   `rocblas_gemm_algo_solution_index`; the measured 2.60–2.67 ms on 4096³ is the
   default solution, not `Gemm_Rocblas_-1140856068`. The old report's
   `rocblas_exact_ms` columns are therefore not a QIR2.1 baseline.
3. **Any implied "hipBLASLt TN was slower/faster than rocBLAS".** The old
   harness never timed non-EXACT hipBLASLt candidates, and its rocBLAS arm was
   the default. No cross-library timing claim is supported by that run.
4. **`weight_layout_status: NN_36PCT_FASTER_BUT_NOT_EXACT`** in `FINAL_VERDICT.json`.

## Retained (retrospective, with limitations)

* The **TN numerical screen** in `RETROSPECTIVE_Q30_TN.csv`: 15 core shapes
  (plus 3 extended) × up to 128 deduplicated hipBLASLt algorithms; 3,200
  candidate entries (1,391 executed); **0 raw-byte EXACT survivors** against the stock
  reference. The C++ stock call was bitwise-equal to the Python reference for
  every retained case, and the TN descriptors are the standard model layout.
  This is a real negative for direct hipBLASLt TN, but it is **not** a fresh
  controlled Q30 A/B and it does not include a rocBLAS solution-index
  requalification.
* The **source-level backend audit**: negative rocBLAS indices are Tensile,
  positive are hipBLASLt (one-based), gfx1100 is not default-hipBLASLt. This is
  unchanged and confirmed against `rocm-7.2.4` source.
* The **epilogue audit**: all 265 base-model tensors have no bias → no GEMM+Bias
  epilogue opportunity.

## Superseded files

* `CROSS_LIBRARY_RAW_TIMINGS.jsonl` (first-run summary records) — retained as
  `CROSS_LIBRARY_RAW_TIMINGS_q30_v1_SUPERSEDED.jsonl`; the corrected
  `CROSS_LIBRARY_RAW_TIMINGS.jsonl` describes the retained screen and the
  blocked fresh run.
* `FINAL_REPORT_ZH.md` — the first-run claim is replaced; the old text is kept
  as `FINAL_REPORT_ZH_q30_v1_SUPERSEDED.md`.
* `FINAL_VERDICT.json` — rewritten with `mission_status: BLOCKED_DEPENDENCY`
  and the retraction fields.

## What would unblock the retracted items

A fresh physical run of `cross_library.cpp` after the host resets the W7900
compute queue. That run must:

1. use `rocblas_gemm_algo_solution_index` for every enumerated negative/positive
   rocBLAS solution;
2. use the corrected NN descriptor (`opA=N`, `opB=N`, `lda=N`, `ldb=K`, `ldc=N`);
3. pass `--preflight` before touching the device;
4. compare candidates on the GPU against the stock reference and record the
   actual `solution_index` / `kernel` / workspace.
