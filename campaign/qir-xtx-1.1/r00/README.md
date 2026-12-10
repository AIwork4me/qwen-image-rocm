# R00 — Legacy baseline sealing (MISSION QIR-XTX-1.1)

This work package seals PR #20 of `AIwork4me/qwen-image-rocm` as the **legacy baseline**
for the measured stack **`WINDOWS_NATIVE_ROCM_7_14_1`** (Windows 10 Pro 26H2,
ROCm 7.14.1 / HIP 7.14.60850 / rocBLAS 5.5.0 / MIOpen 3.5.2 / torch 2.12.0+rocm7.14.1,
RX 7900 XTX gfx1100), after applying eight required scientific corrections.

The baseline commits no acceleration. GEMM coverage is exactly **18/18 executed on
Windows ROCm 7.14.1, 0/18 newly admitted EXACT, 18/18 stock retained, WSL2 0/18,
ROCm 10.2 0/36**. Origami is `NOT_VERIFIABLE`, paging is `NOT_ESTABLISHED`, and the WSL2
performance status is `NOT_EXECUTED` — never 0%.

## Contents

| File | Purpose |
|---|---|
| `LEGACY_BASELINE_ACCEPTANCE.md` | What is accepted as the legacy baseline (LB-01…LB-12), with evidence paths and line numbers; what is explicitly not accepted |
| `LEGACY_CLAIM_CORRECTIONS.json` | Machine-readable ledger of the 10 corrected claims: `claim_id`, `previous_wording`, `corrected_wording`, `evidence_path`, `correction_class`, `verified` |
| `R00_GATE_VERDICT.json` | Per-requirement gate status (`VERIFIED` / `CORRECTED` / `NOT_ESTABLISHED`), merge and tag status, `gate` field |
| `nn_speedup_recompute.py` | Recomputes the NN-layout statistics from `X03/gemm_runs.jsonl` only |
| `nn_speedup_recompute.txt` | Retained stdout of the above (UTF-8) |
| `verify_baseline_counts.py` | Recomputes the structural claims C1–C9 (coverage, Origami absence, memory fields, VAE artifacts, WSL2 blocker) |
| `verify_baseline_counts.txt` | Retained stdout of the above (UTF-8) |

Merge record (created after the merge attempt):
`reports/qir-xtx-1.1/r00/PR20_MERGE_RECEIPT.json`.

## Corrections at a glance

| Claim | Correction |
|---|---|
| R00-C01 | Everything is labelled `WINDOWS_NATIVE_ROCM_7_14_1`; `ROCM102` names only the absent requested stack and never a measurement. Historical file names containing ROCM102 are kept unchanged and disambiguated by this ledger. |
| R00-C02 | 18/18 executed, 0/18 admitted, 18/18 stock retained, WSL2 0/18, ROCm 10.2 0/36 |
| R00-C03 | Geomean **0.751287x**; throughput **-24.87%**; wall time **+33.11%** — three quantities never interchanged |
| R00-C04 | Origami = `NOT_VERIFIABLE`, separate from the three measured `NEGATIVE_RESULT` items |
| R00-C05 | 48 is the HIP `multiProcessorCount` (WGP basis); the card has **96 physical CUs = 48 WGP** |
| R00-C06 | Dedicated VRAM / shared memory / simultaneous occupancy / per-counter peaks / paging are separated; paging `NOT_ESTABLISHED` |
| R00-C07 | VAE Conv2D = cross-stack operator-level re-verification; new contribution is the Windows ROCm 7.14.1 physical evidence; whole VAE not admitted |
| R00-C08 | The retained VAE artifacts conflict (1.5775x vs 1.6415x) → declared range **1.58x–1.64x**, operator-level only |
| R00-C09 | WSL2 gain is `NOT_EXECUTED`, not 0%; historical W7900-vs-XTX numbers are cross-stage observations only |
| R00-C10 | Memory units: 22,962.3 MiB = **22.42 GiB** (not 22.46), 4,369.6 MiB = **4.27 GiB** (not 4.37); 22 GiB target still missed |

## Reproduce

```powershell
cd C:\Users\Rocm\Desktop\Meng\repo
C:\P19\venv\Scripts\python.exe campaign\qir-xtx-1.1\r00\nn_speedup_recompute.py
C:\P19\venv\Scripts\python.exe campaign\qir-xtx-1.1\r00\verify_baseline_counts.py
C:\P19\venv\Scripts\python.exe -c "import json;json.load(open('campaign/qir-xtx-1.1/r00/LEGACY_CLAIM_CORRECTIONS.json',encoding='utf-8'));json.load(open('campaign/qir-xtx-1.1/r00/R00_GATE_VERDICT.json',encoding='utf-8'));print('json ok')"
```

Both scripts read the raw campaign artifacts directly; neither reads the narrative
reports as evidence.
