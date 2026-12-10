# Radiance VAE source RCA — Qwen-Image 2.1

## Finding: `ALREADY_OPTIMIZED` (upstream)

`arch/qwenimage21/qwenimage21.cpp:22` describes the decoder as "a 2-D VAE, 64 latent channels,
16x down, RGBA in and out". The VAE is built from `arch/common/rad_vae2d.h`, whose every
convolution emits the **`conv2d_nhwc`** op (`rad_vae2d.h:113`). The `Vae` struct defaults to
`VAE_CONV_2D` (`:72`); `qwenimage21` never sets `form = VAE_CONV_CAUSAL`. There is therefore no
T=1 Conv3D redundancy to remove for this model: the Conv3D→Conv2D specialization that the prior
QIR work established is **already the upstream graph here**.

`VAE_CONV_CAUSAL` exists only for models whose checkpoints store causal 3-D kernels (Anima, Krea 2,
Wan); it runs the last temporal tap on one frame. Qwen-Image 2.1 does not take that path.

## What is missing on gfx1100

`libr3d` declares **no `conv2d_nhwc` row** (and no `group_norm`, `l2norm_chan`, `attn_dense` or
`gemm_nt_bias`). The op is implemented in `libr4d/r4d_gen.hip:1485` / `r4d_rows.cpp:10990` for
gfx12 and in `libavx` for the host. A gfx1100 VAE decode therefore cannot be dispatched at all.
`RD04` cannot produce a decoder A/B on this GPU even though the graph is already 2-D.

## Consequence

- No new VAE optimization is claimed by this campaign.
- The prior QIR Conv3D→Conv2D result remains a separate contribution; it does not apply here.
- If gfx1100 image support is ever ported, `conv2d_nhwc` is one of the 17 ops that must come with it.
