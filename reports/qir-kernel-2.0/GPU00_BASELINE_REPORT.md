# QIR-KERNEL-2.0 Q00 — Baseline Reproduction & Environment Freeze

## 1. Access and prior-state audit

* `AIwork4me/qwen-image-rocm` main: accessible at `aecc23f`.
* PR #8/#9/#10/#11: merged or archived; prior research closure tags
  `qir-linux-research-1.2` exist. Historical QIR-1.1/1.2 results remain at their
  declared tiers; this mission does **not** upgrade them.
* `9zzg/Hardwear-Station-AMDTest` and `9zzg/moduoduo-Runtime-Image`: **not
  accessible** (`Repository not found` via the egress proxy). The seven Ubuntu
  measurement documents were therefore not readable from source. The Linux
  decisions in this mission use only measurements taken in this environment.
* VAE Conv3D→Conv2D is treated as a separate upstream/product task; this
  mission does not re-open it. No VAE code was changed.

## 2. Actual baseline used

The requested product baseline is 孟总 BF16 F0. Because the product source and
F0 dependency were unavailable, the measured baseline is the reconstructed
`QIR20-REF-BF16-SDPA-W7900`:

* Qwen-Image 2.1 BF16 DiT + BF16 VAE + Qwen3VL BF16 conditioning (frozen .pt);
* ComfyUI 0.43.0 `b5a4321`, ROCm 7.2.4, torch 2.10.0+rocm7.2.4;
* Euler / simple / CFG 1 / denoise 1 / batch 1 / 24 & 40 steps;
* full native attention via PyTorch SDPA priority (AOTriton flash → efficient →
  math), native exact prefix cache;
* no text-encoder execution in the timed GPU path (frozen conditioning).

This substitution is a **declared limitation**, not a silent product claim.

## 3. Reproduction

Four independent server processes at 1024x1024 / 24 steps produced identical
decoded RGB pixels (`9ac1cf72…`) despite different PNG file hashes. Step times
stayed within 1.552–1.564 s. The baseline is therefore deterministic at the
tested point. See `BASELINE_DETERMINISM_REPORT.md`.

Warm-server baseline:

| resolution | steps | DiT | VAE | request wall | sampled peak |
|---|---:|---:|---:|---:|---:|
| 1024² | 24 | 37.459 s | 0.912 s | 38.785 s | 20.26 GB |
| 1024² | 40 | 62.437 s | 0.912 s | 63.765 s | 20.26 GB |
| 1536×1152 | 24 | 73.818 s | 1.434 s | 75.808 s | 22.74 GB |
| 1920×1088 | 24 | 93.999 s | 1.660 s | 96.280 s | 24.42 GB |
| 1536×2048 (12288 tok) | 24 | pending | pending | pending | pending |
| 2752×1536 | 24 | 276.626 s | 3.431 s | 281.033 s | 33.49 GB |

## 4. GPU identity

`gfx1100`, VBIOS `113-D7070910-100`, PCI `0000:23:00.0`, 51,522,830,336 bytes
VRAM (W7900-class 48GiB). It is **not** an RX 7900 XTX 24GB. Target hardware
qualification is `TARGET_HARDWARE_PENDING`.

## 5. Gates

* Full product workflow: T2I 24/40-step runs pass; native editing was not
  available; text encoder frozen-conditioning contract declared.
* F0 actual kernel hit: not testable (F0 absent).
* Baseline determinism: established at 1024/24; declared limits for other
  points.
