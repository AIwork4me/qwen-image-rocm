# Performance attribution — what can and cannot be claimed

**No engine-level Radiance number exists for this GPU.** Radiance cannot run on this host, and its
gfx1100 library has no native rows for 17 Qwen-Image ops (they would fall back to libavx/CPU). The
only same-device measurements are the ComfyUI BF16 baseline (prior QIR-XTX-1.0 X01) and the
kernel-level libr3d i8a8 probe.

## Baseline (same GPU, same host)
ComfyUI BF16, `--cache-none`, E2E including model load:

| resolution | steps | E2E s |
|---|---:|---:|
| 1024x1024 | 24 | 46.67 / 58.94 / 60.31 / 61.08 |
| 1920x1088 | 40 | 135.43 |
| 2048x2048 | 24 | 223.17 |
| 2048x2048 | 40 | 355.47 |

Prior corrected peak for the 2048² path: **22.42 GiB** dedicated (QIR-XTX-1.1 R00 correction).

## Kernel-level projection (not an engine result)
Summing the four DiT GEMMs at 1024² (35.41 ms/block) over 32 blocks gives **1.133 s/step**, i.e.
**22.7 s for 20 steps of GEMM alone**, before attention, TE, VAE and sampling. At 2048² the four
GEMMs are 130.95 ms/block, **4.19 s/step**, i.e. **167.6 s for 40 steps of GEMM alone**.
These projections use the untuned kernel; the engine's tune cache may improve them, but the
measured 43.7–61.3 TOPS is below the prior BF16 stock GEMM (~94.7 TFLOPS), so INT8 WMMA does not
by itself deliver a 1.5x engine win.

## Attribution ledger
1. External conditioning VRAM: **~8.22 GiB** of TE+embedding can be removed in theory (RD02), enough
   to matter at 2048²; **not implemented, not measured**.
2. CPU OpenVINO TE: **not installed**, no E2E.
3. IQ8R + Radiance: **not measured**; vendor card claims 10.5 s at 1024²/20 steps on a 32 GB R9700,
   a different GPU/engine/runtime.
4. Same-precision engine delta: **not measurable** (no Radiance arm).
5. VAE optimization: **no target**, already Conv2D (RD04).

## Verdict
No speedup is claimed. A 1.5x or 2x target cannot be evaluated on gfx1100 until the image op set is
ported and a Linux host exists.
