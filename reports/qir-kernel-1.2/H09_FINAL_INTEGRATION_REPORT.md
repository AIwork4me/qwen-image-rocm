# H09 — Final Integration, E2E, Stability & Linux 24 GB Readiness

Status: **PASS_WITH_DECLARED_LIMITS**.

## Candidate profiles

| profile | contents | tier | status |
|---|---|---|---|
| QIR11-SAFE | Fused QKV + XOR GEMM, stock attention/VAE | S | frozen reference |
| QIR12-ATTENTION-SAFE | + CTA_Q=64 INT8 attention | S (bitwise) | kernel −0.93%; DiT gate <2% → **NOT_ADMITTED alone** |
| QIR12-VAE-SAFE | T=1 conv2d VAE | S (bitwise) | **ADMITTED** (−35% VAE) |
| QIR12-SAFE | QIR11 + ck64 + conv2d VAE | S | **ADMITTED as bitwise integration; E2E gain from VAE, not the DiT gate** |
| QIR12-MEMORY-22G | QIR12-SAFE + exclusive residency + stage release | S | **ADMITTED** (peak 18.96 GB worst, 17.8–17.9 typical) |
| QIR12-MEMORY-16G | same, no fused QKV | S | **ADMITTED research profile** (peak 16.25 GB) |
| QIR12-BF16-NUMERIC | TunableOp BF16 | R | not admitted |
| QIR12-RESEARCH | tiled/fp16/forced-CK/split-KV | R/N | research only |

## Benchmark matrix (single seed 42, frozen p1 conditioning; safe profile = keep)

| resolution | filtered cached step | DiT | VAE | client wall | peak | pixel ref |
|---|---:|---:|---:|---:|---:|---|
| 512² | 209 ms | 6.020 s* | 0.521 s | 7.885 s* | 9.65 GB | dfb8b00d |
| 768² | 461 ms | 3.741 s | 0.288 s | 4.165 s | 10.84 GB | 51736b06 |
| 1024² | 870 ms | 7.026 s | 0.513 s | 8.139 s | 11.79 GB | 7000d052 |
| 1536² | 2303 ms | 18.480 s | 1.190 s | 20.505 s | 17.05 GB | c4a33e4f |
| 2048² | 4991 ms | 40.063 s | 2.166 s | 43.378 s | 23.29 GB | 53c5e1ab |
| 1024×768 | 628 ms | 5.089 s | 0.386 s | 5.697 s | 11.25 GB | 8f923ecd |
| 2048×1536 | 3356 ms | 26.915 s | 1.620 s | 29.526 s | 19.54 GB | e2d11ef6 |

\*512² is the first run of the matrix and includes the cold model load; its step
time and VAE are steady-state.

Memory-profile rows (exclusive residency; each image after the first pays a
DiT reload):

| resolution | step | VAE | wall | device peak |
|---|---:|---:|---:|---:|
| 1024² | 872 ms | 0.552 s | 10.499 s | 4.88 GB |
| 1536² | 2303 ms | 1.220 s | 23.110 s | 12.63 GB |
| 2048² | 5049 ms | 2.179 s | 46.076 s | **17.91 GB** |

The 2048² memory row's wall includes the ~1 s DiT reload and harness overhead;
the GPU compute sum is unchanged (single-image latency).

## Ablation

`FINAL_ABLATION_MATRIX.csv` — VAE conv2d is the dominant E2E win (−1.25 s at
2048²), residency is the dominant memory win (−7.7 GB with stage release and
fused-weight release), attention is ~−17 ms/step. Combined gains are measured,
not multiplied.

## Stability soak (new profile, new candidate)

30 images in one warm server: 20 × 1024², 5 × 2048², 5 mixed
(768², 1024×768, 1536², 1024², 2048×1536), prompts p1/p2/p3, changing seeds,
exclusive residency each image: **0 failures**, max device peak **17,796 MB**,
1024² step median 871 ms / VAE 549 ms, 2048² step 4991 ms / VAE 2184 ms.
This is a **30-image** denominator, not the inherited 120; no inherited
stability result is claimed.

## Contract C / E2E

Contract C = **NOT_ESTABLISHED** (no OpenVINO). Contract B is reported as GPU
compute sum and client-observed wall; a separate server-pipeline wall timestamp
was not instrumented, so it is declared null rather than reconstructed.

## Linux RX 7900 XTX

`RX7900XTX_LINUX_MIGRATION_GUIDE.md`. W7900 physical PASS; 22/16 GiB W7900
proxy PASS; XTX physical **NOT_QUALIFIED** (no hardware). Retuning and validation
checklist included.

## Engineering closure

* New files ruff-clean. Inherited lint remains (99 pre-existing errors across
  older tools/bench files); no global ignores, no tests deleted, no standard
  lowered.
* Pytest: 126 passed, 1 failed (inherited
  `test_quickstart.py::test_stamp_cache_cannot_mask_corruption`, a filesystem
  mtime-resolution issue, not a QIR change).
* Exact-head GitHub CI is expected to be red from the inherited base; the
  delivery state records the actual result.
* No production default changed; every QIR path is opt-in.
