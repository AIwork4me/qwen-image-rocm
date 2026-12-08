# Runtime activation and rollback report

## Activation

`QIR21_EXACT_GEMM=on` in a fresh ComfyUI worker produced `ACTIVE` in every
composition arm with the shipped table SHA256
`f7386f47bd2f318ff4536507d4751420d7ec9c9ac60f5c409dcb9124ae0e4afb`.
The activation self-test compared stock vs activated output for the qualified
4096³ shape and an unknown 12345×37×37 shape: both bitwise equal
(`4709322e...`, `040f9849...`).

## Rollback

* In-process `enable(False)` restores the stock dispatch immediately
  (T19 stock hash equals pre-activation hash), but loaded results remain in
  the manager and the process is `TAINTED`; re-activation is refused with
  `PROCESS_TAINTED`.
* A fresh worker is pristine: `tunable.is_enabled()==false`, zero results, and
  no `tunableop_results*.csv` is written (T20). Stock output is bitwise equal
  to the activated worker's stock-mode reference.
* Install → enable → generate → disable → rollback → stock generate was run on
  a real isolated ComfyUI tree (see `INSTALLATION_TEST_RESULTS.json` and
  `ROLLBACK_TEST_RESULTS.json`).

## Failure injection

All 20 scenarios (T01–T20) were executed in fresh processes. 18 are physical
GPU scenarios; T07 (fake gfx profile) and T15 (forced read_file failure) are
explicitly marked `mock`/`physical=false`. No mock result is used as ROCm
physical evidence. See
`bench/results/qir-kernel-2.1/q21_faults/TUNABLEOP_FAULT_INJECTION_RESULTS.json`.
