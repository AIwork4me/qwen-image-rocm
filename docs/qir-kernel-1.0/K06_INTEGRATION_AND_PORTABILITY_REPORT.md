# K06 — Integration, Full Physical Benchmark & Linux RX 7900 XTX Portability

## 1. Candidate matrix and admission

| ID | Composition | Numerical tier | DiT Δ | E2E Δ | Admission |
|---|---|---:|---:|---:|---|
| QIR-S0 | frozen baseline | reference | — | — | reference |
| QIR-S1 | fused single-stream QKV | **S** (fixed cond) | +1.46% (INT8 1024) | +1.04% (CI incl 0) | **FAIL <2% gate** |
| QIR-S1-BF16 | fused QKV BF16 8-step | **S** | +1.18% | +0.10% | FAIL <2% |
| QIR-S2 | GEMM library/algorithm tuning | INCONCLUSIVE | none validated | none | no candidate |
| QIR-S3 | dequant/GEMM fusion | N/A | already fused; no materialization | — | closed |
| QIR-S4 | forced CK attention | **R** | +2.57% (fused+CK) | +2.66% | REJECT numerics |
| QIR-S5 | block/RoPE/cat fusion | NOT_RUN | ceiling <2% each | — | not implemented |
| **QIR-SAFE** | — | — | — | — | **NONE_ADMITTED** |
| QIR-NUMERIC | — | — | — | — | none (CK fails Tier N) |
| QIR-RESEARCH | QIR-S1, QIR-S1-BF16, fused+CK | S/R | +1.18…+2.57% | — | published, not default |

No production default was changed. The historical BEST remains
PENDING_HUMAN_REVIEW and is not re-labelled.

## 2. Full physical benchmark (all fresh servers, paired 3×3)

### 1024²

| Configuration | Precision | Steps | Warm total median | P95 | DiT median | ms/step | VAE | device peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| REF-BF16-40 | BF16 | 40 | 63.854 s | 63.978 | 62.413 | 1560 | 0.911 | 33.9 GB |
| REF-TURBO-BF16-8 | BF16 | 8 | 13.840 s | 13.906 | 12.507 | 1555 | 0.912 | 33.2 GB |
| REF-TURBO-INT8-8 | INT8 | 8 | 8.535 s | 8.739 | 7.400 | 917 | 0.911 | 27.2 GB |
| QIR-S1-FUSED-QKV | INT8 | 8 | 8.446 s | 8.610 | 7.292 | 905 | 0.911 | 27.6 GB |
| REF-TURBO-INT8-CK-8 | INT8 | 8 | 8.520 s | 8.869 | 7.322 | 908 | 0.910 | 27.2 GB |
| QIR-S1-CK-FUSED | INT8 | 8 | 8.308 s | 8.527 | 7.212 | 895 | 0.911 | 27.8 GB |

### 2048²

| Configuration | Precision | Steps | Warm total | DiT | ms/step | VAE | device peak |
|---|---|---:|---:|---:|---:|---:|---:|
| REF-TURBO-INT8-2048 | INT8 | 8 | 45.763 s | 41.324 | 5156 | 3.417 | 44.19 GB |
| QIR-S1-FUSED-QKV-2048 | INT8 | 8 | 45.704 s | 41.507 | 5180 | 3.416 | 43.79 GB |

2048² fused is **negative/mixed** (DiT −0.44%, total +0.13%) and is not
admitted. BF16 2048² was capacity-gated on 48 GB and is NOT_RUN.

Cold start (fresh server + model load + first PNG) for the INT8 8-step:
22.7–26.8 s; the first smoke before warm caches was 30.7 s. Fresh prompt:
8.7–9.1 s (TE 0.2 s). All definitions are reported separately; see raw records.

## 3. Ablation

- S1 alone: QKV GEMM −16.5 ms/step, quant −10.2 ms, step −15.5 ms (1.7%).
- CK alone: block-0 attention flash→int8, step −1.0%, Tier R.
- S1+CK: step −2.4%, total −2.66%, Tier R.
- S1 at 2048: no gain; attention/memory share grows.
- No K03 GEMM gain was validated; no multiplication of isolated speedups was
  used for any end-to-end claim.

## 4. Memory and 24 GB

All-resident weights ~24.3 GB; 1024² device peak 27.2 GB; 2048² device peak
44.2 GB. The 24 GB RX 7900 XTX therefore requires staged/INT8 TE and, for 2048²,
a ~20 GB scratch reduction. See `RX7900XTX_24GB_MEMORY_BUDGET.md` and the
migration guide. Only XTX-Fast-24G / XTX-Fast-INT8TE-24G are plausible; both
REQUIRES_PHYSICAL_VALIDATION. This campaign makes **no** 7900 XTX physical claim.

## 5. Stability

Soak results (`STABILITY_SOAK_REPORT.md`): see actual completed counts. The full
benchmark itself ran 9 measured requests per profile across 1024 and 2048 with
no crash/NaN; repeated fresh-server processes reproduced timings within CV
<0.6%. If the 100/20 soak target was not completed, the report states the real
count instead of shrinking the denominator.

## 6. Reproducibility and delivery

- Branch: `mission/qir-kernel-1.0-rdna3-dit-acceleration`, stacked on PR #8
  head `538aca6…`, Draft PR against the lab branch (or main after PR #8 merges).
- Published via GitHub Git Data API (git pack transfer is blocked by the egress
  proxy), then re-read from the remote for HEAD/tree/blob verification.
- Weights are not published; model identity is anchored by SHA256 pins.
- Raw traces remain on the ephemeral overlay; they are indexed with SHA and
  regeneration commands in the artifact manifest. All decision-critical
  records, scoreboards, reports and selected images are committed.

## 7. Verdict

K06 integration is complete; **QIR-SAFE = NONE_ADMITTED** under the strict
pre-registered gate. The Tier-S fused QKV is published as a research candidate,
the CK path as a rejected Tier-R result, and the 2048² fusion as a negative
result. The Linux 7900 XTX migration guide is complete as a design; physical
qualification is NOT_ESTABLISHED.
