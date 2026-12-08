# QIR-KERNEL-2.0 Baseline Determinism Report

**Verdict: `BASELINE_DETERMINISTIC_AT_DECODED_PIXELS` for the measured
1024x1024 / 24-step frozen-conditioning configuration.**

## 1. What was compared

Four independent ComfyUI server processes, same model SHA256, same frozen
conditioning tensor, same prompt id `p1-zh-scene`, same seed `42`, same
1024x1024, 24 Euler-simple steps, CFG 1, batch 1:

| run | port | PNG file SHA256 | decoded RGB pixel SHA256 |
|---|---:|---|---|
| smoke | 8200 | `56b0f752…` | `9ac1cf72…` |
| A/B baseline | 8201 | `6c6cccec…` | `9ac1cf72…` |
| A/B baseline (exact test) | 8202 | `a97cd714…` | `9ac1cf72…` |
| A/A repeat | 8203 | `d1731090…` | `9ac1cf72…` |
| exact-GEMM candidate | 8202 | `0e38fa44…` | `9ac1cf72…` |

All five decoded images are byte-identical at the pixel level. The PNG **file**
hashes differ (encoder metadata), which is exactly why file-byte equality must
not be used as quality evidence. Raw data:
`evidence/BASELINE_PIXEL_IDENTITY.json`.

## 2. Step-time stability

Baseline cached-step times across independent processes stayed in
`1.552–1.564 s` (1024x1024, 24 and 40 steps). The 40-step baseline:
`1.556–1.564 s/step`, ksampler `62.437 s`. The candidate arm:
`1.304–1.312 s/step`, ksampler `52.390 s`.

## 3. Determinism limits

* The cross-process A/A test above was executed at 1024x1024 / 24 steps.
* The 40-step high-resolution six-resolution matrix and native editing
  determinism were **not** fully repeated across independent processes in this
  mission window; those are listed as pending, not assumed.
* Baseline determinism is not used to relax any quality gate. Perceptual gates
  are defined independently in `QUALITY_CONTRACT_V1.json`.

## 4. Why this matters for the exact-GEMM claim

Because the stock baseline is pixel-deterministic at the tested point, a
candidate that changes the GEMM algorithm can be tested at the strongest level:
decoded pixel equality. The exact candidate reproduced the identical pixel
SHA256 while reducing the cached step from ~1.558 s to ~1.348 s (24-step) and
from ~1.559 s to ~1.308 s (40-step).
