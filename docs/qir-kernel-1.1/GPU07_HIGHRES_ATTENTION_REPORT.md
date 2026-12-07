# GPU07 — 2048² Attention & Memory Optimization

## 2048² attention truth

Re-captured, not inferred from 1024²:

- CK int8 attention (blocks 1–31): 1782.3 ms/step (34.5%).
- Block 0 flash BF16: 222.6 ms (4.3%).
- Total attention: 2005 ms / 5170 ms = **38.8%**.
- GEMM: 2525 ms (51.1%); quant 185 ms; AdaLN 88 ms.

## Backend comparison

| Variant | cached step | VAE | peak | image |
|---|---:|---:|---:|---|
| Default (31 CK + flash block0) | 5.157 s | 3.42 s | 27.2 GB | ref |
| Forced CK all 32 | **4.989 s (−3.3%)** | 3.75 s | 26.5 GB | LPIPS 0.0255 / SSIM 0.9749 → **Tier R** |
| Quad cross-attention | 5.167 s | 3.65 s | 27.4 GB | no gain |
| lowvram | 5.153 s | 3.73 s | 26.5 GB | no change |

The checkpoint's own `comfy_attention.config` already selects CK int8 for blocks
1–31; CLI global overrides only change block 0. Forced CK is faster but changes
the numeric trajectory; it is rejected for Safe.

## What was not implemented

A01/A02/A03/A05/A07/A09 custom attention kernels (tile autotune, split-KV,
independent Q/KV tiles, layout fusion) were **NOT_RUN**. The existing CK int8
attention is at ~74 TFLOPS (1024²) and ~38 TFLOPS (2048²); writing a faster exact
kernel is a multi-week effort and was outside the safe envelope. A04 query
chunking was negatively probed via quad cross-attention. A06 exact prefix KV,
A08 QK norm+RoPE fusion, A10/A11 precision split are existing and were verified
in the pipeline.

## Memory: the real 2048² peak is VAE

DiT phase 9.77 GB, VAE phase 26.5 GB. Tiled VAE Pareto:

| tile | peak | VAE | +cost | SSIM vs untiled |
|---|---:|---:|---:|---:|
| untiled | 27.2 GB | 3.4 s | 0 | 1 |
| 1536 | 21.70 GB | 12.3 s | +8.1 s | 0.9991 |
| 1024 | 13.26 GB | 14.9 s | +10.9 s | 0.9988 |
| 512 | 9.81 GB | 25.6 s | +21.3 s | 0.9942 |

1024²: 13.59 GB, ≤22 GB with no cost.
