# QIR-KERNEL-1.2 — Executive Summary (EN)

**Mission:** RDNA3 high-resolution attention + low-memory VAE on a physical
gfx1100 W7900-class 48 GiB GPU with Qwen-Image 2.1.
**Stack:** ROCm 7.2.4 / torch 2.10.0+rocm7.2.4 / ComfyUI `b5a4321` /
comfy-kitchen 0.2.40. **Base:** PR #10 head `34172c8` (open, stacked draft).

## Headline

The 2048² attention is **already at the INT8 compute wall**: 76.74 TOPS
effective (31 blocks, QK+PV = 136.8 TFLOP) against a 100.1 TOPS pure-issue
ceiling, a 94.2 TOPS LDS-fed ceiling and a 90.3 TOPS real-GEMM rate. Its 41.2%
share (2061.6 ms of a 5008 ms cached step) is quadratic token scaling, not a
scheduling defect. A one-line CTA_Q=64 schedule is the only bitwise win found
(kernel 57.40→56.79 ms, full 31-block kernel 1781.0→1764.4 ms); the step-level
effect is below run noise. The ≤1500 ms target needs ≥91% real-GEMM efficiency;
≤1000 ms is physically impossible in INT8 (floor 1366 ms).

The VAE is where the real win is. The Qwen-Image 2.1 VAE is a Wan-2.2-layout
`WanVAE` with `temporal_kernel=1`: every decode is T=1 and the 5D convolutions
were running through `slow_conv_dilated3d` → `vol2col` → GEMM → `col2im`, plus
215k copy calls. The **T=1 CausalConv3d → conv2d specialization is bitwise** and
cuts 2048² decode **3.42 → 2.21 s (−35.4%)** and 1024² **0.90 → 0.55 s
(−39.2%)**. Combined with DiT-exclusive residency and stage-wise allocator
release:

| profile | 2048² peak | VAE | image | tier |
|---|---:|---:|---|---|
| QIR-SAFE 1.1 (DiT+VAE resident) | 27.19 GB | 3.42 s | reference | S |
| **QIR12-MEMORY-22G** | **18.96 GB (17.66 GiB)** | **2.21 s** | **bitwise** | **S** |
| **QIR12-MEMORY-16G** (no fused QKV) | **16.25 GB (15.13 GiB)** | **2.21 s** | **bitwise** | **S** |

The honest cost is a **≈ +1.0 s DiT reload per image after the first**, measured
in a 30-image mixed soak (0 failures, peak ≤17.80 GB). Tiled VAE fails the
pre-registered N_MEMORY gate (SSIM 0.9979, seam 0.118 ≫ 2/255) and is not
admitted as quality-equivalent; untiled now fits 16 GiB, so tiling is only
needed below that.

## Fresh baseline (3 seeds, paired, pixel-exact)

| profile | 1024² cached / DiT / wall | 2048² cached / DiT / wall | peak |
|---|---|---|---|
| Original INT8 | 918 ms / 7.401 s / 8.528 s | 5158 ms / 41.377 s / 45.660 s | 27.19 GB |
| QIR-SAFE 1.1 | **874 ms / 7.054 s / 8.235 s** | **5008 ms / 40.193 s / 44.633 s** | 26.69 GB |

## Scientific closure

* 10 prior-report errata published (units, configs, NOT_RUN attribution, NaN
  JSON, TOPS denominators, tiled costs, Contract B definition, CTA_K audit).
* 36 historical NOT_RUN rows reconciled with their unrelated scores cleared.
* Full 8-step DiT tensor trajectory is **bitwise identical** between QIR-SAFE
  1.1 and the QIR12 candidate (ck64 + conv2d VAE + residency); final image
  bitwise identical.
* Attention API mutations (wrong scale/KV swap/missing tile/duplicate
  tile/wrong mask/head permutation) are all detected.
* 30-image mixed-resolution/prompt/seed soak: 0 failures, new profile.
* Inherited BF16 TunableOp remains **Tier R** (first-step latent max|Δ| 0.1328
  > 0.05); the new QIR12 BF16 non-inferiority protocol is pre-registered and
  does not retroactively re-score it.
* Contract C = **NOT_ESTABLISHED** (no OpenVINO runtime). RX 7900 XTX =
  **NOT_QUALIFIED** (no hardware); the migration guide is included.
* Exact-head CI is still red from the inherited base (99 Ruff errors across
  older tools/bench files + one inherited test failure); all QIR-1.2 files are
  ruff-clean, tests are 126 passed / 1 failed (inherited).

## Admission

* **QIR12-SAFE**: Fused QKV + XOR GEMM + CTA_Q=64 attention + T=1 conv2d VAE,
  bitwise/pixel-exact; DiT 8-step wall gain is dominated by the VAE side
  (Contract B compute 43.61 → ~42.3 s at 2048²).
* **QIR12-VAE-SAFE**: T=1 conv2d specialization, bitwise, −35%.
* **QIR12-MEMORY-22G / -16G**: Tier-S memory profiles with the declared reload
  cost; not speed claims for repeated images.
* **QIR12-BF16-NUMERIC**: NOT_ADMITTED (Tier R).
* **QIR12-RESEARCH**: tiled VAE, fp16 VAE, forced INT8 block 0, split-KV.

## Answer to the morning question

**Attention was not brought to 1500 ms — it is compute-bound at ~77 TOPS and
the measured schedule win is ~1%. The low-memory VAE problem *was* solved:
untiled, pixel-exact 2048² decode now fits 16 GiB at 2.21 s, a 35% decode
speedup, with a disclosed +1 s/image DiT reload. New Tier-S admission: the
KV-cache-free residency profiles and the T=1 2D VAE specialization.**
