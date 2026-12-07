# Claim → Evidence Matrix (QIR-KERNEL-1.1)

Every row is backed by a raw record, not a hand-written scoreboard. Paths are relative to the repo unless noted.

| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | gfx1100 INT8 WMMA pure-issue ceiling ≈100.1 TOPS | `bench/results/qir-kernel-1.1/mma_peak2.json` | MEASURED |
| C2 | LDS-fed INT8 WMMA ceiling ≈94.2 TOPS | `bench/results/qir-kernel-1.1/mma_peak.json` | MEASURED |
| C3 | BF16 WMMA pure-issue ceiling ≈100.08 TFLOPS | `results/bf16_peak.json` (mission overlay) | MEASURED |
| C4 | XOR LDS GEMM 90.3 TOPS gate_up vs 86.0 baseline | `GEMM_TILE_SCOREBOARD.csv`, `sweep_gemm.json` | MEASURED, bitwise |
| C5 | 256-row / dual-M / BK64 / double-buffer are negative | `GEMM_TILE_SCOREBOARD.csv`, `focus2.log` | MEASURED |
| C6 | XOR GEMM 1024² DiT −3.2%, cached −3.2%, pixel exact | `ab/i8_1024_p1_v3/record.json`, images | MEASURED |
| C7 | Fused QKV+XOR 1024² DiT 7.050 s (−4.73%) | `ab/i8_1024_p1_qkvablation/record.json` | MEASURED, Tier S |
| C8 | Paired 95% CI excludes 0 | `PAIRED_BOOTSTRAP_3SEED.json`: 1024 [0.3357,0.3492] s n=6; 2048 [1.185,1.195] s n=3 | MEASURED |
| C9 | 2048² FusedQKV+XOR −2.88% PASS | `ab/i8_2048_fused3_base_fusedqkv_gemm/record.json` | MEASURED, Tier S |
| C10 | 2048² attention = 38.8% of step | `profiles/int8_2048_base/key_averages.json` | MEASURED |
| C11 | Forced CK 2048² −3.3% but Tier R | `ab/i8_2048_ck/record.json`, `quality_2048_variants.json` | MEASURED |
| C12 | BF16 TunableOp 40-step 53.682 s (−15.7%) | `ab/bf16_40_p1/record.json` | MEASURED |
| C13 | BF16 TunableOp trajectory Tier R | `util_trajectory.json` max|Δ|=2.07, cos=0.9984 | MEASURED |
| C14 | BF16 image non-inferior | `util_images.json`, `quality_bf16_i8.json` | MEASURED (human pending) |
| C15 | BF16 shape TFLOPS 52.5/59.5/50.7 → 68.8/71.6/72.8 | `torch_bf16.json`, `tunableop.json` | MEASURED |
| C16 | rocBLAS/hipBLASLt layout check bug fixed | `kernels/rdna3/*_sweep.cpp` LAYOUT_CHECK PASS | REPRODUCED |
| C17 | 1024² peak 13.59 GB, no TE resident | `FINAL_DIT_STEP_SCOREBOARD.csv`, `vram_timeline_2048.json`, profiler | MEASURED |
| C18 | 2048² VAE (not DiT) is the memory peak | `vram_timeline_2048.json` (DiT 9.77 GB → VAE 26.5 GB) | MEASURED |
| C19 | Tiled VAE 21.70 GB at +8.1 s | `MEMORY_PARETO_FRONTIER.csv` | MEASURED |
| C20 | Pixel-exact across 7 resolutions, 2 seeds | `RESOLUTION_MATRIX` + image comparison | MEASURED |
| C21 | p3 OCR CER=0 for INT8 and BF16 variants | `quality_bf16_i8.json` | MEASURED |
| C22 | Contract C NOT_ESTABLISHED | no OpenVINO TE; inherited PyTorch CPU TE 137–207 s | DECLARED NOT_ESTABLISHED |
| C23 | 100×1024 + 20×2048 soak, 0 failures | `campaign/qir-kernel-1.1/SOAK_SUMMARY.json` | PASS |
| C24 | Mutation gate rejects wrong scale/K/tail/barrier | `KERNEL_RACE_QUALIFICATION.json`, `mutation.json` | PASS (all 4 rejected) |
| C25 | ISA: 48×ds_load_b128, 0 spills, 176 VGPR | `docs/qir-kernel-1.1/ISA_ANALYSIS.md` | MEASURED |

**No claim uses theoretical TOPS, upstream hardware numbers, or kernel microbench as an E2E result.**
