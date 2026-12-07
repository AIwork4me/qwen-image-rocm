# QIR-KERNEL-1.2 — Claim → Evidence Matrix

Every row is backed by a raw record; paths are relative to the repo unless
stated (`/opt/work/qir12/...` is the local raw artifact store, sha256-indexed in
`campaign/qir-kernel-1.2/ARTIFACT_MANIFEST.json`).

| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | QIR-SAFE 1.1 fresh baseline: 874 ms / 7.054 s (1024²), 5008 ms / 40.193 s (2048²), VAE 0.912/3.417 s, pixel-exact 3 seeds | `/opt/work/qir12/artifacts/h00_baseline/*`; `FRESH_BASELINE_SCOREBOARD.csv` | MEASURED |
| C2 | Attention share 14.95% → 41.2% (kernel time), because tokens ×4 and attention work ×16 | `ATTENTION_STEP_TOTALS.csv`, `ATTENTION_ROOFLINE.json`; profiles | MEASURED |
| C3 | INT8 2048² attention = 76.74 TOPS (76.6% of 100.1 pure-issue; 85.0% of real GEMM) | `ATTENTION_ROOFLINE.json`; `traces/prof2048_cached` | MEASURED |
| C4 | CTA_Q=64 is bitwise and −1.07% kernel (57.397→56.788 ms; 31-block 1781.0→1764.4 ms) | `ATTENTION_TILE_SCOREBOARD.csv`; `/opt/work/qir12/artifacts/h02/*`; `patches/qir-kernel-1.2/attention_ctaq64.patch` | MEASURED |
| C5 | CTA_Q=256 −12.4%, CTA_Q=32 −45.7% (CV 7%), LDS pad 8 2.7× slower, CTA_K=128 slower + not bitwise | same scoreboard | MEASURED (negative) |
| C6 | Step-level effect of CTA_Q=64 is below run-position noise (AB/BA flips sign) | `/opt/work/qir12/artifacts/h02_ab*`; `prof2048_ck64` | NOT_ESTABLISHED at step level |
| C7 | Block 0 BF16 flash 219–279 ms (15.9–20.1 TFLOPS); forced INT8 −3.4% step but Tier R (fresh seed SSIM 0.399, LPIPS 0.431) | `/opt/work/qir12/artifacts/h03h04/forcedck2048*` | MEASURED |
| C8 | Triton 3.6 AMD: generic libdevice has `rint`, `triton.language.extra.hip.libdevice` does not → compile fails | `triton_rca.json` | RCA |
| C9 | T=1 CausalConv3d→conv2d is pixel-byte identical and −35.4% (2048²) / −39.2% (1024²) VAE | `VAE_NUMERICAL_SCOREBOARD.csv`; `quality_conv2d*.json` | MEASURED, Tier S |
| C10 | 22 GiB profile: worst observed 18.96 GB, matrix/soak 17.8–17.9 GB; pixel-exact | `VAE_RESIDENCY_ABLATION.csv`, `FINAL_MEMORY_SCOREBOARD.csv`, soak.json | MEASURED |
| C11 | 16 GiB profile (no fused QKV): 16.25 GB, 2.21 s VAE, pixel-exact | `/opt/work/qir12/artifacts/h06/mem16_final` | MEASURED |
| C12 | Tiled VAE 1536/1024/512 fail the pre-registered N_MEMORY gate (SSIM 0.9979/0.9970/0.9928; seam 0.118/0.114/0.224 ≫ 2/255) | `VAE_NUMERICAL_SCOREBOARD.csv`; `quality_tiled_2048.json` | MEASURED (negative) |
| C13 | Full 8-step DiT latent trajectory and final image bitwise between QIR-SAFE 1.1 and QIR12 | `/opt/work/qir12/artifacts/h08/trajectory_compare.json` | MEASURED |
| C14 | Attention 6/6 mutations and VAE 5/5 mutations detected | `ATTENTION_MUTATION_RESULTS.json`, `VAE_MUTATION_RESULTS.json` | MEASURED |
| C15 | Cross-process and cross-prompt pixel-exact (p2 seed1001, p3 seed1002 vs stock baseline) | `/opt/work/qir12/artifacts/h03h04/repro_p2b`, `h08/base_p2b`, `base_p3b` | MEASURED |
| C16 | 30-image mixed soak, 0 failures, peak 17.80 GB | `/opt/work/qir12/artifacts/h09_soak/soak.json` | PASS (30-image denominator) |
| C17 | BF16 TunableOp 40-step 65.326→55.305 s (−15.3%) fresh; still Tier R (inherited first-step latent divergence) | `/opt/work/qir12/artifacts/h03h04/bf16_40`; inherited `util_trajectory.json` | MEASURED |
| C18 | 36 historical NOT_RUN rows re-listed with unrelated scores cleared | `REMAINING_EXPERIMENT_RECONCILIATION.csv` | DONE |
| C19 | Contract C NOT_ESTABLISHED (no OpenVINO) | `ENVIRONMENT_LOCK.json` | DECLARED |
| C20 | RX 7900 XTX physical NOT_QUALIFIED (no hardware); guide complete | `RX7900XTX_LINUX_MIGRATION_GUIDE.md` | DECLARED |
| C21 | New files ruff-clean; inherited 99 Ruff errors and 1 inherited test failure remain; pytest 126 passed / 1 failed | local runs recorded in `GITHUB_DELIVERY_STATE.json` | MEASURED |

**No claim uses theoretical TOPS, another GPU's data, or a microbenchmark as an
E2E result. No prediction without a measurement is marked MEASURED.**
