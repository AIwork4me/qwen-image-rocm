# X06 — VAE Conv3D→Conv2D Requalification (Windows native, ROCm 7.14.1)

## Source facts (audited, file:line in QWEN_IMAGE_SOURCE_AUDIT.md)

* The Qwen-Image 2.1 VAE is `comfy.ldm.wan.vae2_2.WanVAE` (Wan 2.2 layout), 64 channels, 16× spatial, `temporal_kernel=1`.
* `CausalConv3d` lives in `comfy/ldm/wan/vae.py:16-47`; conv3x3 with tk=1 gives kernel `(1,3,3)`, padding `(0,1,1)`.
* **No Conv3d→Conv2d specialization exists upstream** in this checkout. The only T=1 handling is the temporal-padding fold and an early `z.unsqueeze(2)`.
* Real first decoder conv: `decoder.conv1.weight` = `[1152, 64, 1, 3, 3]`, BF16, bias `[1152]`.

## Operator qualification on the real weight

Input `x` = BF16 `[1,64,64,64]` (a 1024²-legal latent spatial size), padding 1.

| Check | Result |
|---|---|
| CPU `conv3d(x[:,:,None], w)` vs `conv2d(x, w[:,:,0])` | **raw bytes equal** |
| GPU same comparison | **raw bytes equal** — SHA-256 `c3ef850c…ea87` on both sides |
| differing elements / max abs err | 0 / 0.0 |
| Conv3D time | 0.2285 ms |
| Conv2D time | 0.1392 ms |
| Speedup | **1.64×** |
| Guard: temporal kernel == 1 | true → specialization legal |
| Guard mutation: tk=3 | must fall back (rejected) |

This establishes the **mathematical equivalence and the operator-level gain** on real weights. It does **not** establish a VAE-level gain: the decoder has hundreds of convolutions, `conv1` is one of them, and the end-to-end VAE decode was not instrumented per-stage.

## Not done / not claimed

* Full decoder hash comparison (RGBA/alpha) was **not** run — `RAW_ARTIFACT_NOT_RETAINED` does not apply, it simply was not executed.
* No upstream patch was applied to ComfyUI; the measurement is a standalone operator test.
* Historical 34–44% VAE claims are not inherited.

**Verdict:** `OPERATOR_EQUIVALENT_EXACT`, `FULL_VAE_NOT_ESTABLISHED`. A Linux product integration may use this specialization only after a per-stage decoder qualification.
