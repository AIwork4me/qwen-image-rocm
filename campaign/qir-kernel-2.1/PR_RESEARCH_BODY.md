## QIR-KERNEL-2.1 — Exact BF16 GEMM + Conv2D VAE Composition, Guard Assurance and Technology Transfer

This PR closes the W7900 reference research for the composition of the two
previously validated assets:

- **EXACT BF16 GEMM** (15 real Qwen-Image 2.1 shapes, bitwise-selected rocBLAS
  solutions, TunableOp lookup table with tuning disabled).
- **Singleton Conv3D → Conv2D VAE** (T=1, kernel_t=1, zero temporal padding,
  BF16, guarded at `comfy.ops.Conv3D._conv_forward`).

### What is included

- 2×2 factorial A/B/C/D composition matrix across the 8 mandatory resolutions,
  independent Worker per arm, frozen conditioning, paired seeds.
- 24/40-step DiT trajectory hashes, VAE float/RGBA and decoder-stage hashes,
  pixel exactness, mutation tests.
- Source-level TunableOp RCA + 20-scenario fault-injection matrix.
- Four-layer runtime guard, transactional activation, TAINTED/worker-restart
  recovery, real install/health/rollback test.
- Full research reports, claim-evidence matrix, raw JSON/CSV evidence.

### Headline results (W7900)

- 1024²/24 D vs A: see `bench/results/qir-kernel-2.1/q24_composition/`.
- 1024²/24, 40; 1536×1152; 1920×1088; 2048×1536; 1536×2048; 2048×2048;
  2752×1536 all measured. Pixels and latents exact for A/B/C/D.
- 2048×2048 (16384 tokens) is a declared stock-GEMM fallback because the shape
  is not in the 15-shape table.

### Explicit limitations

- Baseline is `QIR21-REF-BF16-SDPA-W7900`, **not** product F0.
- No physical RX 7900 XTX 24GB; `TARGET_HARDWARE_PENDING`.
- Human review, OCR engine, editing workflow and 16h long window are pending.
- TunableOp is process-wide; product use requires a dedicated worker.

Research PASS here does **not** imply product admission.
