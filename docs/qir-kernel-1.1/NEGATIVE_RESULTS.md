# Negative Results (QIR-KERNEL-1.1)

Negative results are first-class outcomes and are retained with evidence.

| ID | Hypothesis / technique | Result | Evidence |
|---|---|---|---|
| N1 | 100–120 TOPS reachable (H1) | **Falsified**: pure WMMA ceiling 100.1 TOPS, LDS-fed 94.2 | mma_peak2.json / mma_peak.json |
| N2 | Dual-M 256-row shared-B improves gfx1100 Qwen GEMM (#338) | Bitwise correct after fixes; 87.4 vs 90.3 TOPS | GEMM_TILE_SCOREBOARD.csv |
| N3 | 256-row/grouped ordering improves Qwen GEMM (#340) | 87.7–88.4 TOPS, no gain | GEMM_TILE_SCOREBOARD.csv |
| N4 | Coalesced activation staging | 87.4 vs 90.3 | GEMM_TILE_SCOREBOARD.csv |
| N5 | BK64 or BK256 | 82.3 / 79.9 | GEMM_TILE_SCOREBOARD.csv |
| N6 | 4×4 TM4TN4 warp tile | 88.1 | GEMM_TILE_SCOREBOARD.csv |
| N7 | Double-buffered LDS (one barrier/K-tile) | 82.2; 64 KiB LDS drops second CTA | GEMM_TILE_SCOREBOARD.csv |
| N8 | 2048² Fused QKV benefit | −1.83% GEMM-only; combined not established | ab/i8_2048_* |
| N9 | Forced CK attention is safe | Faster (−3.3%) but LPIPS 0.0255, SSIM 0.9749 → Tier R | ATTENTION_KERNEL_SCOREBOARD.csv |
| N10 | Quad cross-attention / lowvram helps 2048² | no speed/VRAM gain | ATTENTION_KERNEL_SCOREBOARD.csv |
| N11 | BF16 TunableOp is Tier N safe | latent max|Δ|=2.07, cos=0.9984 → Tier R | util_trajectory.json |
| N12 | 2048² peak is DiT/attention | DiT 9.77 GB; VAE 26.5 GB | vram_timeline_2048.json |
| N13 | 24 GB fits 2048² without tiled VAE | 26.5–27.3 GB, NO | MEMORY_PARETO_FRONTIER.csv |
| N14 | 1.0 hipBLASLt/rocBLAS layout invalid | checker bug; GEMM correct | LAYOUT_CHECK PASS |
| N15 | HIP Graph/torch.compile can add ≥2% | GPU busy 98.9%; upper bound <1% | GPU08 report |
| N16 | INT4/W4A8/W4A4 native speedup applicable now | no Qwen 2.1 low-precision checkpoint; capability only | GPU08 report |
| N17 | TeaCache/TaylorSeer/DeepCache/First-Block safe on 8-step Turbo | no compatible implementation; high error risk | GPU08 report |
