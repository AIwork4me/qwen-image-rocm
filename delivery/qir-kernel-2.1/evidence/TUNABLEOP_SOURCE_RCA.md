# Q21 — TunableOp Source-level RCA (PyTorch 2.10.0 ROCm)

**Build identity:** `2.10.0+rocm7.2.4.git3d3aa833`, HIP `7.2.53211`,
`torch.version.git_version = 3d3aa833db84eed6b7f5595cb5f162c2f78300a4`.
Source files reviewed at that exact commit:

| File | Key lines |
|---|---|
| `aten/src/ATen/cuda/tunable/Tunable.cpp` | singleton, manager merge, validators, lazy file read |
| `aten/src/ATen/cuda/tunable/Tunable.h` | `TuningResultsManager` API |
| `aten/src/ATen/cuda/tunable/TunableOp.h` | dispatch / unknown-shape behaviour |
| `aten/src/ATen/cuda/tunable/GemmCommon.h` | GEMM parameter signature |
| `aten/src/ATen/cuda/tunable/TunableGemm.h` | `GemmTunableOp_BFloat16_TN` signature |
| `torch/csrc/cuda/Module.cpp` | Python bindings (`_cuda_tunableop_*`) |

The downloaded source files and the line-level citations are kept in
`campaign/qir-kernel-2.1/TUNABLEOP_SOURCE_IDENTITY.json` (hashes) and the raw
source is not retained (`RAW_ARTIFACT_NOT_RETAINED`; URL + commit + SHA256 in
the manifest).

## 1. `enable(True)` scope

`getTuningContext()` returns a **process-wide static singleton**
(`Tunable.cpp:35`). `EnableTunableOp(true)` sets `enable_` on that singleton.
Every `at::cuda::blas::gemm/bgemm/scaled_mm` routed through
`GemmTunableOp` / `GemmAndBiasTunableOp` / `ScaledGemmTunableOp` in the same
process consults it. It is not per-model, not per-node and not per-tensor.
`IsTunableOpEnabled()` has a hard override: `PYTORCH_TUNABLEOP_ENABLED=1`
returns true even after `enable(False)` (`Tunable.cpp:519`).

## 2. Unknown shape with `tuning_enable(False)`

`TunableOp::operator()` (`TunableOp.h`) looks up `(op_signature,
params_signature)`. If absent **and tuning is disabled**, it does not tune and
does not record (unless `PYTORCH_TUNABLEOP_RECORD_UNTUNED=1`); it falls through
to `ResultEntry::Default()` and calls the originally registered PyTorch
implementation. Physical proof: 3-step 1024² run with verbose=3 produced 577
`ResultEntry found` for the three qualified 4096-token shapes and 444
`no result, using default` calls for prefix/unknown shapes (see
`TUNABLEOP_UNKNOWN_SHAPE_REPORT.md`).

## 3. `read_file()` semantics

`TuningContext::ReadFile` (`Tunable.cpp:798`) parses the CSV into a local map,
validates **all** validators, and only then calls `manager_.Load(results)`.
`Load` → `DisjointMerge` → `AddImpl`, where **an existing entry wins** and the
new one is ignored (`Tunable.cpp:79-92`, `249-277`). Therefore:

* read_file is **merge**, not replace;
* repeated loads are idempotent for identical rows;
* a conflicting pre-existing in-memory or cache row silently shadows the
  shipped table;
* there is no public clear/reset/delete-results API (`Module.cpp:1606-1936`).

## 4. Validator failure and partial state

Validator failure happens **before** `manager_.Load`, so no rows are loaded and
no partial state is committed by that call. The lazy first use
(`GetTuningResultsManager`, `Tunable.cpp:728`) also calls `ReadFile` once; a
failed read leaves the manager empty. However, malformed individual data rows
with fewer than 3 fields are only logged and skipped by PyTorch. A truncated
file whose validators are intact can therefore load a **prefix subset**. QIR2.1
does not rely on PyTorch parsing: `solution_table.py` requires SHA256, all five
validators, exact 4-field rows, a terminating newline, no duplicates and the
full qualified shape set before activation.

## 5. `enable(False)` and rollback

`enable(False)` sets `enable_=false`; stock GEMM is restored in the same
process **unless** `PYTORCH_TUNABLEOP_ENABLED=1` is set. Loaded entries remain
in memory but are not consulted while disabled. QIR2.1 marks the process
`TAINTED` after any activation because the entries cannot be cleared. Guaranteed
pristine fallback therefore uses a fresh worker; `rollback.sh` stops the worker
and `qualify_*`/health checks verify stock bitwise behaviour in a new process.

## 6. Existing caches and exit writeback

The first manager use reads `set_filename()` (else
`PYTORCH_TUNABLEOP_FILENAME`, else `tunableop_results.csv` with the device
ordinal inserted, e.g. `tunableop_results0.csv`). A pre-existing row shadows
the shipped row (section 3). T20 shows that QIR2.1 activation with tuning
disabled writes **no** results file at exit. Realtime append only happens in
`TuningResultsManager::Add` when tuning is enabled and record-untuned is off
(`Tunable.cpp:118-150`); the destructor only closes the file.

## 7. Thread safety and process scope

The result map is mutex-protected (`std::scoped_lock` in Add/Lookup/Load), so
concurrent GEMMs are safe. QIR2.1 additionally serialises its own activation
transaction with a process lock. External components can still
`enable(True/False)` the singleton later; the cheap dispatch guard detects the
state change but cannot prevent it. This is why the product path requires a
dedicated worker rather than sharing a long-lived multi-node process.

## 8. The signature does not identify model weights

`GemmParams::Signature()` is
`transa transb m n k lda ldb ldc` (`GemmCommon.h:290`); `alpha/beta` are not in
the key (`BLASSignature` only). The table is therefore a shape-level lookup.
Bitwise identity was qualified on Qwen-Image 2.1 BF16 activations; another
model that issues the same shape is not covered by that evidence. QIR2.1
enforces Qwen-only profile semantics and a dedicated worker; it does not claim
generic shape-level bitwise identity.

## 9. Answers to the 12 questions

| # | Question | Answer |
|---|---|---|
| 1 | `enable(True)` scope | process-wide singleton; all TunableOp GEMMs; env can force it |
| 2 | unknown shape, tuning off | stock `Default`; no tune, no record |
| 3 | `read_file` | merge, existing wins; never replace |
| 4 | reload duplicate | no change; first/earlier entry wins |
| 5 | validator failure | rejected before Load; no rows committed |
| 6 | malformed/duplicate/truncated | PyTorch may load a valid prefix; QIR parser rejects all such tables |
| 7 | `enable(False)` | restores stock unless `PYTORCH_TUNABLEOP_ENABLED=1` |
| 8 | existing cache | lazily read on first use and can shadow the table → guard refuses |
| 9 | multiple GPUs | one process-wide manager; validators are bound to the live device at first use; not a per-device table store |
| 10 | other models/nodes | affected; same-process GEMMs use the same lookup |
| 11 | hidden state | filename, enable, tuning, loaded results; results cannot be publicly cleared |
| 12 | env/exit writeback | env is cached at first read; tuning-off produces no exit write; record-untuned can write and is rejected |

## Physical verification

* T01 ACTIVE; T16 idempotent; T17 concurrent activation/GEMM safe.
* T09 unknown shape bitwise stock; T10 FP16 bitwise stock.
* T12 conflicting `tunableop_results0.csv` → activation refused; bypass probe
  confirms the old row wins.
* T13 pre-enabled TunableOp → refused; T15 forced read failure → TAINTED,
  TunableOp disabled.
* T19 in-process rollback returns stock bitwise, re-activation refused as
  `PROCESS_TAINTED`; T20 fresh worker is stock and no cache is written.
* T02–T08, T11 malformed table/profile/cache cases all rejected at preflight.

Full results: `bench/results/qir-kernel-2.1/q21_faults/TUNABLEOP_FAULT_INJECTION_RESULTS.json`.
