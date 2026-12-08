# QIR-KERNEL-2.0 Baseline Reproduction Report

## 1. Result

The frozen BF16 reference baseline was reproduced from model SHA256
`89f4158d…` on the W7900-class gfx1100 48GiB lab card with ComfyUI 0.43.0
(`b5a4321`) and ROCm 7.2.4 / torch 2.10.0.

Measured baseline (frozen conditioning, warm server, second generation):

| resolution | steps | DiT ksampler | cached step | VAE decode | request wall | VRAM sampled peak |
|---|---:|---:|---:|---:|---:|---:|
| 1024x1024 | 24 | 37.459 s | 1.558 s | 0.912 s | 38.785 s | 20.26 GB |
| 1024x1024 | 40 | 62.437 s | 1.559 s | 0.912 s | 63.765 s | 20.26 GB |
| 1536x1152 | 24 | 73.818 s | 3.073 s | 1.434 s | 75.808 s | 22.74 GB |
| 2752x1536 | 24 | 276.626 s | 11.444 s | 3.431 s | 281.033 s | 33.49 GB |

Cold first generation (same server, round 0, distinct warm-up seed):

| resolution | steps | first request wall | first cached step |
|---|---:|---:|---:|
| 1024x1024 | 24 | 45.15 s | 1.587 s |
| 1024x1024 | 40 | 70.19 s | 1.588 s |
| 1536x1152 | 24 | 81.96 s | 3.089 s |
| 2752x1536 | 24 | 330.73 s | 13.367 s |

## 2. Token accounting

For Qwen-Image 2.1, the cached DiT step processes only target image tokens:

| resolution | target tokens | step-0 M (prefix+target) |
|---|---:|---:|
| 1024x1024 | 4096 | 4148 |
| 1536x1152 | 6912 | 6964 |
| 1920x1088 | 8160 | 8212 |
| 1536x2048 / 2048x1536 | 12288 | 12340 |
| 2752x1536 | 16512 | 16564 |

The TunableOp ledger confirms the real GEMM keys (`tn_4096_4096_4096`,
`tn_24576_4096_4096`, `tn_4096_4096_12288`, and the corresponding M values).

## 3. What was actually run

* Frozen conditioning `.pt` tensors (SHA256 recorded), QIRCondLoader path.
* `qwen_image_2.1_bf16.safetensors` (not the Turbo 8-step model).
* 24 and 40 native Euler-simple steps, CFG 1, denoise 1.
* Fresh server process per arm; one warm-up generation and one measured
  generation per arm, except the A/A determinism set (four independent servers).
* Decoded-pixel comparison, never PNG-file-byte comparison.

## 4. Not reproduced

* The product F0/AITER Triton attention path: the product source and F0
  dependency were unavailable. The reference baseline uses stock ComfyUI SDPA.
* Full six-resolution × 24/40-step matrix at 40 steps for the two largest
  resolutions (GPU-time bound). These rows stay `NOT_RUN`, not estimated.
* Native image editing: the available Qwen-Image-2.1 base checkpoint and the
  accessible workflows did not provide a verified native editing path; the
  product editing source was private.
* Text-encoder execution inside the timed request (frozen conditioning
  contract). This is a declared lab contract, not a full product E2E.

## 5. Reproduction command

`delivery/qir-kernel-2.0/scripts/reproduce.sh` runs 1024x1024 at 24 and 40
steps, fresh baseline and exact arms, then writes
`evidence/PERFORMANCE_SCOREBOARD.csv`. Run
`scripts/qualify_w7900_linux.sh` for the gated qualification report.
