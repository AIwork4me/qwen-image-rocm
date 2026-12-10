# Legacy Baseline Acceptance — QIR-XTX-1.0 / PR #20

- Mission: **QIR-XTX-1.1**, work package **R00** (legacy baseline sealing)
- Baseline object: PR #20 head `38c45aa9738c83520a7c3247279149da62998a9c` on branch `mission/qir-xtx-1.0-dual-track-rocm102`
- Measured-environment label: **`WINDOWS_NATIVE_ROCM_7_14_1`**
- Corrections ledger: `campaign/qir-xtx-1.1/r00/LEGACY_CLAIM_CORRECTIONS.json` (10 claims)
- Merge record: `reports/qir-xtx-1.1/r00/PR20_MERGE_RECEIPT.json` (created after the merge)

This document states exactly what is accepted as the legacy baseline, under which
environment label, with which corrections, and what is explicitly **not** part of it.
Every accepted item below is backed by a retained file in this repository; nothing
is accepted from narrative prose alone.

---

## 1. Environment scope of the label

`WINDOWS_NATIVE_ROCM_7_14_1` denotes exactly one physical stack:

| Component | Value | Evidence |
|---|---|---|
| OS | Windows 10 Pro 26H2 build 26300.9974 | `reports/qir-xtx-1.0/FINAL_VERDICT.json:16` |
| GPU | AMD Radeon RX 7900 XTX, gfx1100, PCI `1002:744c`, 25,753,026,560 B VRAM | `campaign/qir-xtx-1.0/windows_native/X00/DUAL_TRACK_GPU_IDENTITY.json:4-12` |
| Compute units | 96 physical CUs = 48 WGP; HIP runtime counter `multiProcessorCount` = 48 (WGP basis) | `campaign/.../X00/DUAL_TRACK_GPU_IDENTITY.json:17` + §4 C05 |
| Driver | 32.0.32029.2010 | `campaign/.../X00/DUAL_TRACK_GPU_IDENTITY.json:7` |
| HIP | 7.14.60850 (`amdhip64_7.dll`) | `campaign/.../X00/ROCM102_LIBRARY_IDENTITY.json:13` |
| rocBLAS | 5.5.0 | `campaign/.../X00/ROCM102_LIBRARY_IDENTITY.json:14` |
| MIOpen | 3.5.2 | `campaign/.../X00/ROCM102_LIBRARY_IDENTITY.json:15` |
| PyTorch | 2.12.0+rocm7.14.1 | `campaign/.../X00/ROCM102_LIBRARY_IDENTITY.json:12` |

Absent and therefore never measured: **ROCm 10.2**, **WSL2**, **native Linux**.
`ROCM102_LIBRARY_IDENTITY.json` is a *version-deviation* record: it stores the
ROCm 10.2 request in `requested_by_mission` and the installed 7.14.1 stack in
`actually_installed`, with `version_match: false` (`:18`) and an explicit statement
that all results are qualified as ROCM7141, not ROCM102 (`:19`). The token `ROCM102`
appears in historical file names only; **in no file of this repository does it label a
measurement**, and it is not used as a measured-environment label in any R00 document.

---

## 2. Accepted legacy baseline items

| ID | Accepted item | Status | Evidence |
|---|---|---|---|
| LB-01 | Physical GPU and software-stack identity are established for one card | VERIFIED | `X00/DUAL_TRACK_GPU_IDENTITY.json:1-37`; `X00/ROCM102_LIBRARY_IDENTITY.json:10-19` |
| LB-02 | 18-shape BF16 GEMM **stock baseline** executed on Windows ROCm 7.14.1, medians retained per shape | VERIFIED | `X03/gemm_runs.jsonl:1-18`; `X03/NATIVE_GEMM_EXACT_SCOREBOARD.csv:1-19` |
| LB-03 | **0/18 newly admitted EXACT acceleration**; all 18 slots fall back to stock | VERIFIED | `reports/qir-xtx-1.0/GEMM_36_SLOT_QUALIFICATION_MATRIX.csv:2-19` (exact_accelerated=FALSE, stock_fallback=TRUE, executed=TRUE) |
| LB-04 | **WSL2: 0/18 executed**; **ROCm 10.2: 0/36 executed**; no cross-platform measurement exists | VERIFIED | `GEMM_36_SLOT_QUALIFICATION_MATRIX.csv:20-37`; `campaign/qir-xtx-1.0/wsl2/X00/WSL2_TRACK_BLOCKER.json:8-11` |
| LB-05 | NN-layout negative result, recomputed: geometric mean **0.751287x**, **18/18 slower**, throughput **-24.87%**, wall time **+33.11%** | CORRECTED | `campaign/qir-xtx-1.1/r00/nn_speedup_recompute.txt:29-34` |
| LB-06 | Fused SDPA backends are unusable on this stack (FLASH/EFFICIENT raise `hipErrorInvalidValue`, CUDNN has no kernel); only MATH executes, and neither MATH candidate is byte-exact | VERIFIED | `X04/ATTENTION_BACKEND_RESULT.json:1-44`; `X00/WINDOWS_NATIVE_CAPABILITY_MATRIX.csv:12-13` |
| LB-07 | BF16 fused QKV rejected: not byte-exact (K/V differ), 0.97x-1.10x, +3.22 GB model memory | VERIFIED | `X08/FUSED_QKV_OPERATOR_RESULT.json:1-70` |
| LB-08 | VAE Conv3d->Conv2D operator-level equivalence on the real `decoder.conv1` weight is bit-exact; gain is operator-level only, declared range 1.58x-1.64x | CORRECTED | `X06/VAE_CONV_OPERATOR_RESULT.json:18-32`; `X06/VAE_CONV3D_TO_CONV2D_REQUALIFICATION.md:19-25` |
| LB-09 | BF16 24 GB feasibility: 2048² at 40 steps completes in 355.47 s; dedicated per-process peak 22.42 GiB (22,955.9-22,962.3 MiB), so the 22 GiB target is **missed** | VERIFIED | `X01/full_model_runs.jsonl:7`; `X07/NATIVE_BF16_MEMORY_TIMELINE.jsonl:5-6`; `verify_baseline_counts.txt:32-38` |
| LB-10 | Whole-model wall times are retained for 7 generations (2 x 1024²/24, 1 x 1920x1088/40, 1 x 2048²/24, 1 x 2048²/40, plus cold 46.67 s and initial 61.08 s runs) and 1 cached repeat | VERIFIED | `X01/full_model_runs.jsonl:1-8` |
| LB-11 | Origami is **NOT_VERIFIABLE** — never executed, identity not established, no X05 artifact exists | CORRECTED | `campaign/qir-xtx-1.1/r00/verify_baseline_counts.txt:10` |
| LB-12 | No acceleration of any kind is admitted; `admitted_incremental_optimizations` is empty | VERIFIED | `reports/qir-xtx-1.0/FINAL_VERDICT.json:66` |

### 2.1 The 18-shape stock baseline (LB-02)

Medians in ms, stock = hipBLASLt TN, from `X03/gemm_runs.jsonl`, reproduced by
`nn_speedup_recompute.txt:8-25`:

| M x N x K | role | stock ms | candidate NN ms | speedup |
|---|---|---:|---:|---:|
| 4096x4096x4096 | attention_projection | 1.540264 | 1.862104 | 0.827163 |
| 4096x24576x4096 | gate_up | 8.993430 | 12.156851 | 0.739783 |
| 4096x4096x12288 | down | 4.679855 | 6.010666 | 0.778592 |
| 6912x4096x4096 | attention_projection | 2.531142 | 3.129644 | 0.808764 |
| 6912x24576x4096 | gate_up | 15.156528 | 20.369094 | 0.744094 |
| 6912x4096x12288 | down | 7.447055 | 10.263017 | 0.725620 |
| 8160x4096x4096 | attention_projection | 3.047660 | 3.835829 | 0.794525 |
| 8160x24576x4096 | gate_up | 17.448263 | 24.183639 | 0.721490 |
| 8160x4096x12288 | down | 8.925660 | 12.061735 | 0.739998 |
| 12288x4096x4096 | attention_projection | 4.471461 | 5.984620 | 0.747159 |
| 12288x24576x4096 | gate_up | 26.309444 | 36.172949 | 0.727324 |
| 12288x4096x12288 | down | 13.475714 | 18.355691 | 0.734144 |
| 16384x4096x4096 | attention_projection | 5.914991 | 7.955017 | 0.743555 |
| 16384x24576x4096 | gate_up | 35.974390 | 49.357926 | 0.728847 |
| 16384x4096x12288 | down | 17.988617 | 24.593719 | 0.731431 |
| 16512x4096x4096 | attention_projection | 6.125029 | 7.947002 | 0.770735 |
| 16512x24576x4096 | gate_up | 36.703630 | 49.522941 | 0.741144 |
| 16512x4096x12288 | down | 18.106313 | 24.826343 | 0.729319 |

Sum stock = 234.8394 ms, sum candidate = 318.5888 ms (arithmetic total-time ratio
0.737124, **not** the geometric mean). Stock throughput range 88.10-94.15 TFLOPS
(`X03/NATIVE_GEMM_EXACT_SCOREBOARD.csv:1-19`).

---

## 3. Corrections applied before sealing

All ten corrections are recorded claim-by-claim in
`campaign/qir-xtx-1.1/r00/LEGACY_CLAIM_CORRECTIONS.json` with previous wording,
corrected wording, evidence path and verification. Summary:

| Correction | Claim | What changes |
|---|---|---|
| Measured-environment label | R00-C01 | Everything is labelled `WINDOWS_NATIVE_ROCM_7_14_1`; ROCM102 names only the absent requested stack |
| GEMM coverage | R00-C02 | 18/18 executed on Windows ROCm 7.14.1, 0/18 admitted, 18/18 stock retained, WSL2 0/18, ROCm 10.2 0/36 |
| NN statistics | R00-C03 | Geomean 0.751287x recomputed; throughput -24.87%; wall time +33.11%; the three quantities are never interchanged |
| Origami | R00-C04 | `NOT_VERIFIABLE`, separated from the three measured `NEGATIVE_RESULT` items |
| Hardware identity | R00-C05 | 48 is the WGP-basis runtime counter; the card has 96 physical CUs = 48 WGP |
| Shared memory | R00-C06 | Dedicated VRAM, shared system memory, simultaneous occupancy, per-counter peaks and paging are separated; paging `NOT_ESTABLISHED` |
| VAE novelty | R00-C07 | Cross-stack operator-level re-verification, not a new algorithm; new contribution is the Windows ROCm 7.14.1 physical evidence; whole VAE not admitted |
| VAE figures | R00-C08 | Retained artifacts conflict (1.5775x vs 1.6415x); declared range 1.58x-1.64x, operator-level only, `RECONCILIATION_REQUIRED` |
| Cross-platform status | R00-C09 | WSL2 gain is `NOT_EXECUTED`, not 0%; historical W7900-vs-XTX numbers are cross-stage observations only |
| Memory units | R00-C10 | 22,962.3 MiB = **22.42 GiB** (not 22.46) and 4,369.6 MiB = **4.27 GiB** (not 4.37); the target is still missed |

---

## 4. Key corrections in detail

### C03 — how 0.751x converts (never mix the three quantities)

Recomputed from the 18 raw records (`nn_speedup_recompute.py`, stdout retained):

- per-shape speedup `S_i = stock_ms_i / candidate_ms_i`, range **0.721490 … 0.827163**, all < 1;
- geometric mean `G = exp(mean(ln S_i))` = **0.751287**;
- **throughput reduction** `(1 - G) * 100` = **24.87%**;
- **wall-time increase** `(1/G - 1) * 100` = **33.11%** (33.16% if the rounded 0.751 is used).

"25% slower" is therefore wrong: 25% is the throughput reduction, 33% is the wall-time
increase, 0.7513x is the speedup ratio. None of the three may stand in for another.
Total-time ratio (Σstock/Σcandidate = 0.737124) is also not the geometric mean.

### C05 — 96 CUs, not 48

The RX 7900 XTX (gfx1100, Navi 31) has **96 physical compute units organised as 48
workgroup processors (WGP)**, two CUs per WGP. The HIP runtime's `multiProcessorCount`
reports **48** because it counts WGPs. The retained record keeps the raw runtime value
(`DUAL_TRACK_GPU_IDENTITY.json:17`, field name `compute_units`), but any text derived
from it must read "48 WGP = 96 CU", never "48 CU".

### C06 — shared-memory counter is not paging evidence

The X07 timeline retains **only per-counter peaks** (`pid_dedicated_peak_mib`,
`pid_shared_peak_mib`, `adapter_dedicated_peak_mib`, `peak_total_mib`, medians) and no
migration, eviction, fault or copy event field at all
(`verify_baseline_counts.txt:15-16`). Therefore:

| Quantity | Value | Status |
|---|---|---|
| Dedicated VRAM, per-process counter peak (4 load-resident runs) | 22,955.9-22,962.3 MiB = 22.418-22.424 GiB (22.42 GiB) | ESTABLISHED |
| Shared system memory, per-process counter peak | 302.0-4,731.6 MiB = 0.29-4.62 GiB | ESTABLISHED |
| Simultaneous dedicated + shared occupancy | — | NOT_ESTABLISHED (independent maxima, ~400 ms samples) |
| Combined footprint | — | NOT_ESTABLISHED |
| Actual paging / migration events | — | NOT_ESTABLISHED (no event recorded) |

A non-zero shared-memory counter alone does not prove paging. What *is* established is
that the dedicated-counter peak already exceeds the 22 GiB (= 22,528 MiB) research
target, so the target is **not met** (`X07/BF16_MEMORY_SOURCE_RCA.md:19`).

The legacy narrative also mis-converted the units: it reports 22.46 GiB for the 2048²/40
dedicated peak and 4.37 GiB for its shared peak, but 22,962.3 MiB = **22.4241 GiB** and
4,369.6 MiB = **4.2672 GiB**. 22.46 GiB would require 22,999.0 MiB and 4.37 GiB would
require 4,474.9 MiB, neither of which exists in the raw timeline
(`verify_baseline_counts.txt:32-38`). The baseline therefore states **22.42 GiB**
dedicated and **4.27 GiB** shared; the 22 GiB target remains missed either way.

### C08 — declared VAE figure conflict

| Artifact | Stock ms | Candidate ms | Ratio |
|---|---:|---:|---:|
| `X06/VAE_CONV_OPERATOR_RESULT.json:30-32` | 0.254733 | 0.161476 | **1.577527x** |
| `X06/VAE_CONV3D_TO_CONV2D_REQUALIFICATION.md:19-21` | 0.2285 | 0.1392 | **1.641523x** |
| `reports/qir-xtx-1.0/NATIVE_VS_WSL2_FINAL_SCOREBOARD.csv:4` | 0.2285 | 0.1392 | 1.641523x |

Each artifact is internally consistent; the conflict is between artifacts and cannot be
resolved from disk. The baseline quotes **1.58x-1.64x, operator-level only**, and
neither endpoint may be extended to the whole VAE.

---

## 5. Explicitly NOT accepted

| Item | Status | Why |
|---|---|---|
| ROCm 10.2 measurements (any track) | **0/36 executed** | ROCm 10.2 was never installed (`ROCM102_LIBRARY_IDENTITY.json:18-19`) |
| WSL2 measurements / WSL2 gain | **NOT_EXECUTED** | WSL2 never installed (`WSL2_TRACK_BLOCKER.json:8-11`: exit 50, no Lxss key) |
| Any admitted acceleration / acceleration profile | **none** | 0 exact candidates across GEMM, attention, fused QKV, VAE end-to-end |
| Origami selection or identity | **NOT_VERIFIABLE** | never executed; no X05 artifact; rocBLAS BF16 `not_implemented` |
| Whole-VAE gain | **NOT_ESTABLISHED** | only one operator measured; decoder not instrumented per stage (`X06...md:25`) |
| Paging / system-memory migration | **NOT_ESTABLISHED** | no migration event captured (§4 C06) |
| Simultaneous dedicated+shared occupancy | **NOT_ESTABLISHED** | independent per-counter peaks only |
| Cross-platform performance comparison (WSL2, Linux, historical W7900) | **NOT_EXECUTED / cross-stage only** | no second platform, no common kernel identity |
| Product admission | **NOT_ESTABLISHED** | `FINAL_VERDICT.json` product_admission field; requires owner acceptance |

---

## 6. Verification record

| Check | Result | Artifact |
|---|---|---|
| NN statistics recomputed from raw JSONL | 18 records, all `speedup_B_vs_A` reproduced to 1e-9, geomean 0.751287 | `nn_speedup_recompute.txt` |
| Structural baseline counts | C1-C10 all pass (18/18 executed, 0 exact, 18 fallback, 0 WSL2, no X05, no paging fields) | `verify_baseline_counts.txt` |
| Local pytest at `38c45aa` | exact command `C:\P19\venv\Scripts\python.exe -m pytest tests -q` (exit code 2): **`1 skipped, 2 warnings, 7 errors in 1.33s`**; with `-p no:cacheprovider`: `1 skipped, 7 errors in 1.38s`; extended run: **`25 failed, 55 passed, 3 skipped, 26 errors in 6.23s`** — all pre-existing environment/checkout conditions, detailed in §7 | command output quoted in §7 |
| Exact-head CI on `38c45aa` | **PASS** (CPU test gate) | PR #20 `statusCheckRollup`, run 48464097359 |
| JSON validity of R00 artifacts | parsed with `python -c "import json;json.load(...)"` | see `README.md` |

---

## 7. Pre-existing test conditions at `38c45aa` (not hidden, not caused by R00)

The local run uses `C:\P19\venv` (pytest 9.2.0). At the untouched baseline commit it
does **not** pass, for three environmental reasons that predate this work package:

1. **Missing dev dependency**: `jsonschema` is not installed in `C:\P19\venv`. This
   produces 6 of the 7 collection errors (`tests/test_core.py`, `test_experiments.py`,
   `test_linux_w7900.py`, `test_quickstart.py`, `test_result_schema.py`,
   `test_run_comfyui.py`) and 3 import failures via `bench/core.py:10`.
   CI installs it with `uv run --with jsonschema` (`.github/workflows/ci.yml:29`), which
   is why the exact-head gate is green while the local venv is not.
2. **Sparse checkout**: the repository is a sparse-checkout worktree
   (`core.sparseCheckout=true`, gitdir `C:/Users/Rocm/Desktop/image/.git/worktrees/repo`).
   Paths such as `phase1-diffusers/generate.py`, `bench/results/`, `results/raw/` and
   `integrations/comfyui/qir12_lab/guards.py` are tracked but absent from the working
   tree, producing the remaining collection error and most `FileNotFoundError` failures.
3. **Confined temp directory**: pytest's numbered temp directories under
   `C:\Users\Rocm\AppData\Local\Temp\dsh-*` cannot be created/listed by this session,
   producing 19 of the 26 errors (the other 7 are the collection errors above) and
   several failures with `PermissionError: [WinError 5]`. This is a session sandbox
   condition (approval prompts disabled; the ACL repair path needs an unconfined run),
   not a repository defect.

A Python `AssertionError` remains in `tests/test_qir_kernel_2_1_delivery.py:31`
(CSV sha256 live `3583ff5e…` vs expected `da596a1c…`), consistent with line-ending
transformation of a committed CSV in the Windows worktree; it is recorded as
pre-existing and is not used as evidence for any R00 claim.

**Authoritative gate for the merge decision is the exact-head CI check on
`38c45aa9738c83520a7c3247279149da62998a9c`, which is PASS.** The local run is recorded
here for transparency only.

---

## 8. Use rules for downstream missions

1. Cite this baseline only under the label `WINDOWS_NATIVE_ROCM_7_14_1`.
2. Use the 18-shape table in §2.1 as the stock reference; never attribute it to ROCm 10.2,
   WSL2 or Linux.
3. Quote the VAE result as "operator-level, bit-exact, 1.58x-1.64x"; never as a VAE gain.
4. Never quote a WSL2 percentage of any sign; the status is `NOT_EXECUTED`.
5. Do not treat the shared-memory counter as paging; carry `NOT_ESTABLISHED` forward.
6. Do not aggregate Origami with measured negative results.

---

## 9. Reproduction

```powershell
# from C:\Users\Rocm\Desktop\Meng\repo
C:\P19\venv\Scripts\python.exe campaign\qir-xtx-1.1\r00\nn_speedup_recompute.py
C:\P19\venv\Scripts\python.exe campaign\qir-xtx-1.1\r00\verify_baseline_counts.py
C:\P19\venv\Scripts\python.exe -m pytest tests -q
```

The two scripts print every number quoted above and refuse to read the narrative
reports as evidence.
