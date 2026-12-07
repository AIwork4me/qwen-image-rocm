# QIR-KERNEL-1.1 — Executive Summary (EN)

**Mission:** RDNA3 full-stack DiT compute optimization on a physical AMD gfx1100 48 GB (W7900-class) GPU.
**Date:** 2026-12-07 · ROCm 7.2.4 / PyTorch 2.10.0+rocm7.2.4 / ComfyUI 0.43.0 / comfy-kitchen 0.2.40.

## Headline

The gfx1100 INT8 WMMA **instruction-issue ceiling is ~100.1 TOPS** (pure MMA probe), and **~94.2 TOPS** with the LDS fragment traffic a real GEMM needs. The historical ~85 TOPS baseline was therefore already 86% of the pure ceiling and 91% of the LDS ceiling. **115–120 TOPS is physically unreachable on this part; 100 TOPS is the pure-issue limit.** The real available headroom was ~5–10%, not 35%.

Within that envelope we delivered a **bitwise-exact** (Tier S) optimization that passes the pre-registered ≥2% DiT gate:

| 1024² INT8, frozen conditioning | DiT 8-step | Cached step | GPU pipeline |
|---|---:|---:|---:|
| Fresh baseline | 7.400 s | 918 ms | 8.311 s |
| XOR-LDS INT8 WMMA GEMM | 7.164 s (−3.2%) | 889 ms (−3.2%) | 8.075 s (−2.8%) |
| Fused QKV + XOR GEMM | **7.050 s (−4.73%)** | **873.5 ms (−4.8%)** | **7.960 s (−4.2%)** |

- Paired bootstrap (n=4, AB/BA orders): saving **0.293 s, 95% CI [0.237, 0.350] s** — excludes zero.
- Mechanism: XOR-swizzled LDS with 128-bit aligned fragment loads; 4×`ds_load_b32` → 1×`ds_load_b128`; 32 KiB LDS keeps two workgroups resident; GEMM 86.0→90.3 TOPS (+4.9%). Inputs/outputs remain bitwise identical; PNG pixels identical at 512/768/1024/1536/2048/non-square and across processes.
- The 256-row (#340) and dual-M (#338) approaches, double-buffered LDS, BK64/256, coalesced staging and larger warp tiles were all physically tested and are **negative** on these Qwen-Image 2.1 shapes.

## Other measured outcomes

- **2048²**: GEMM-only −1.83% (below the 2% gate); attention is 38.8% of the step (2005 ms/step). Forced CK attention is 3.3% faster but Tier R (LPIPS 0.0255). Fused-QKV+GEMM measured −1.9…−3.8% under clock drift → **NOT_ESTABLISHED**.
- **BF16 regression recovery**: PyTorch TunableOp selects rocBLAS `-1140856079` for the gfx1100 TN shapes, lifting 52.5/59.5/50.7 → 68.8/71.6/72.8 TFLOPS. **BF16 40-step 63.663→53.682 s (−15.7%)**, beating the historical 55.21 s (stretch ≤50 s not reached). Numerics fail the inherited Tier-N latent gate (max|Δ|=2.07, cos=0.9984) → **Tier R**; image-level is non-inferior (SSIM 0.99+, LPIPS 0.0023–0.011, OCR exact). Human review pending. Do not ship as Safe.
- **Memory**: 1024² INT8 peak **13.59 GB** (TE removed by CPU-TE architecture). At 2048² the DiT itself uses only ~9.8 GB; the **VAE decode** is the 26.5 GB peak. Tiled VAE gives a real Pareto: 21.70 GB (+8.1 s), 13.26 GB (+10.9 s), 9.81 GB (+21.3 s). **24 GiB W7900 proxy PASS with declared cost**; RX 7900 XTX physical validation is still required.
- **Sweep-tool correction**: the QIR-1.0 “layout check failed” was a checker bug (bf16 decoded as float). Fixed, validated by an independent integer reference plus a transpose negative control; rocBLAS/hipBLASLt sweep data is valid again.
- **Contract C is NOT_ESTABLISHED**: no CPU OpenVINO TE qualification; the inherited PyTorch-CPU TE takes 137–207 s/prompt and is not used as E2E evidence. GPU-side verification confirms no TE weights are resident.

## Admission

- **QIR-SAFE: ADMITTED (opt-in only)** — Fused QKV + XOR GEMM, 1024², Tier S, −4.73% DiT, CI excludes 0, pixel-exact. No production default is changed.
- **QIR-NUMERIC (BF16 TunableOp): NOT_ADMITTED** — Tier R under the inherited latent gate; image-level non-inferior, pending human review.
- **QIR-MEMORY**: 1024² admitted (13.59 GB, no cost); 2048² admitted only as a memory profile (21.70 GB at +8.1 s) — not a speed claim.
- **QIR-EXPLORATORY: NOT_RUN / CAPABILITY_ONLY** — no compatible implementations; no exploratory speed claim.
- **RX 7900 XTX: NOT_QUALIFIED** — portability guide only; all target-hardware items are REQUIRES_PHYSICAL_VALIDATION.

## Answer to the morning question

**Yes, RDNA3 DiT single-step performance was genuinely improved: XOR-swizzled LDS + aligned 128-bit INT8 WMMA GEMM, combined with Fused QKV, cuts 1024² DiT from 7.400 s to 7.050 s (−4.73%) with pixel-exact quality; the same approach is worth migrating to RX 7900 XTX after recompilation, shape re-tuning and physical validation.**
