# SC02 Numerical Evaluator Assurance Report

## 1. gpu_compare() audit and fix

`bench/qir_kernel_21/q30/cross_library.cpp` previously ignored every HIP status
inside `gpu_compare()`. A failed allocation, memset, launch, sync or readback
left `diffs=0`, which callers interpreted as EXACT.

The corrected comparator:

- validates non-null buffers, non-zero and bounded element count;
- checks `hipMalloc`, `hipMemset`, launch (`hipGetLastError`), sync, all three
  device-to-host readbacks and frees;
- returns `CompareResult` with `ok`, `reference_valid`, `candidate_valid`,
  `compared_element_count`, `expected_element_count`, `diffs`, `max_abs`,
  `nonfinite`, `error_stage`, `error_code`, `error_message`;
- EXACT is allowed only when `ok && compared==expected && diffs==0 &&
  nonfinite==0`. `raw_byte_equal()` implements this contract.

A comparison failure now aborts the experiment with
`GPU_RUNTIME_FAIL code=COMPARATOR_EXECUTION_FAILED`; it cannot become EXACT.

## 2. Repeatability test fix

The old hipBLASLt code zeroed `dD2`, re-ran the Gemm object still bound to `dD`,
then compared `dD` against the untouched `dD2`. The corrected code constructs a
second `hipblaslt_ext::Gemm` bound to `dD2`, initializes/runs/synchronizes it, and
compares the two real outputs. The L2 TN/NN 128x256x64 GPU tests both report
`repeat_equal=true`.

## 3. Independent CPU comparator

`bench/qir_kernel_21/q30/numerical_evaluator.py` implements a fail-closed
raw-byte comparator over BF16 buffers with explicit state and fault injection.
It is an independent oracle for small GPU comparator checks and CI.

Verified cases (15/15 expected):

- identical finite bytes -> EXACT allowed;
- one-element difference, +/-0, NaN payload, Inf sign -> rejected;
- non-finite identity -> rejected under the normal finite-workload contract;
- wrong dtype, short candidate, expected-count mismatch -> execution failed;
- injected alloc/init/launch/sync/readback/partial-readback -> execution failed
  with `different_element_count=0` and `exact_allowed=False`.

False EXACT count: **0**. Receipts:
`EVALUATOR_MUTATION_RESULTS.json`, `EVALUATOR_FAILURE_STATE_MATRIX.csv`.

## 3.1 GPU comparator negative detection

A second L2 case flipped one byte in `ref.bin` for TN `128x256x64`. The GPU
comparator reported `compare_ok=true`, `diffs=1`, `max_abs=0.0078125`, and no
candidate became EXACT. Receipt:
`bench/results/qir-closure-2.2/gpu_l2_small_safe/tn_128x256x64_mutated_reference_harness.json`.
This is a positive detection test, not a GPU fault-injection test.

## 4. Boundary

This report proves CPU evaluator behavior and that the GPU comparator source
fails closed. It does not prove HIP memory safety on all device configurations;
the 4096³ diagnostic shows real-shape stock-reference identity still needs a
controlled requalification. Non-finite model outputs remain outside the normal
EXACT admission contract.
