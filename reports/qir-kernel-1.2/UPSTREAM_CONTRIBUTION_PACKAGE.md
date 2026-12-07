# Upstream Contribution Package (QIR-KERNEL-1.2)

All patches below were measured on a physical gfx1100 W7900. No upstream PR is
opened automatically; these are ready-to-review artifacts.

## 1. Comfy-Org/comfy-kitchen — INT8 attention CTA_Q=64 on RDNA

* Patch: `patches/qir-kernel-1.2/attention_ctaq64.patch`
  (`constexpr int kCtaQ = 128` → `64` in
  `comfy_kitchen/backends/hip/sage_attention/int8_attn.hip`).
* Source parity: the 0.2.42 tree builds bitwise-identical attention vs the
  0.2.40 wheel on real Q/K/V (sha256 `50c709e4…c5b1`).
* Evidence: real 2048² cached-step dump, 30 timed iterations:
  57.397 ms → 56.788 ms (−1.07%), 76.87 → 77.69 TOPS, p95 57.49 → 56.90 ms,
  bitwise identical on every head, 50-rep repeat-stable. Full 31-block kernel
  time 1781.0 → 1764.4 ms.
* Why it works: 4 waves/CTA instead of 8 keeps the same LDS and register
  footprint while doubling resident CTAs; K/V traffic per query is unchanged.
* Context: complements the existing source note that the 128-key tile is slower
  on RDNA. CTA_Q=256, CTA_Q=32 and LDS-pad 8 were measured slower; CTA_K=128
  is not bitwise (reduction-order change).
* Suggested PR title: `hip int8_attn: CTA_Q=64 improves occupancy on gfx11`.

## 2. Comfy-Org/ComfyUI — T=1 CausalConv3d as 2D convolution

* Where: `comfy/ldm/wan/vae2_2.py` / `comfy/ldm/wan/vae.py` CausalConv3d.
* Change: when `x.shape[2] == 1` and `weight.shape[2] == 1` and temporal
  padding is zero, run `F.conv2d` on the squeezed input and re-insert the
  singleton temporal axis. The Qwen-Image 2.1 VAE (`WanVAE` with
  `temporal_kernel=1`, `patch_size=1`) satisfies this on every image decode.
* Evidence (2048² real latent): VAE decode 3.42 s → **2.21 s (−35.4%)**;
  1024² 0.90 s → 0.55 s; **pixel-byte identical** images at both resolutions
  and across rounds; device peak unchanged or lower (no vol2col buffers).
* The 5D path currently decomposes to `vol2col + GEMM + col2im`
  (`aten::slow_conv_dilated3d`), which is the hotspot; the 2D rewrite avoids
  that decomposition.
* Suggested PR title: `wan vae: decode T=1 latents with 2D convolutions`.

## 3. ROCm/MIOpen — bf16 conv chooses the naive solver

* Observation: on gfx1100/ROCm 7.2.4, 2D bf16 convolutions at VAE shapes select
  `naive_conv_ab_nonpacked_fwd_nchw_*` + `Im2d2Col_v2` + Tensile GEMM (verified
  by a standalone profiled conv). This is much slower than an implicit-GEMM
  solver and allocates a large workspace (~2.8 GiB device at the 2048² VAE
  peak).
* Ask: a solver/find-db sanity check for bf16 NCHW on gfx11, or guidance on the
  intended `MIOPEN_FIND_MODE`/workspace-cap policy under PyTorch. A find-db
  sweep was BLOCKED_TIMEBOX here and is the top remaining VAE optimization.

## 4. Not upstreamed (research-only)

* `QIR12_ATTN_LIB` ctypes injection, exclusive residency, stage
  `empty_cache`, fused-QKV release: these are lab integrations in
  `integrations/comfyui/qir12_lab` and are intentionally opt-in.
* Split-KV: not implemented; the public `int8_attention` API does not expose
  per-row LSE, and 2048² query parallelism already saturates the device.
