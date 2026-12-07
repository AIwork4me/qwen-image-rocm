# H05 — VAE Source-level Profiling & Memory RCA

Status: **PASS**. Contract V (VAE-only) measured on frozen real DiT latents.

## V1 — The real Qwen-Image 2.1 VAE

The checkpoint is not a Stable-Diffusion AutoencoderKL. `comfy/sd.py` identifies it
as the **Wan 2.2 decoder layout with `temporal_kernel=1`, `patch_size=1`, RGBA**
(`decoder.middle.0.residual.0.gamma` + head kernel `T=1` + 4 output channels):

| property | value | evidence |
|---|---|---|
| class | `comfy.ldm.wan.vae2_2.WanVAE` | sd.py:843–852 |
| latent | 64 channels, spatial ×16 (T=1) | checkpoint `conv2.weight (64,64,1,1,1)` |
| decoder | `Decoder3d`: conv1 64→1152, middle (2 resblocks + attention 1152 @128²), 5 upsample stages, head 144→4 | state-dict shapes |
| channel ladder | 1152 → 1152 → 1152 → 576 → 288 → 144 | `upsamples.*.residual.*` |
| spatial ladder | 128² → 256² → 512² → 1024² → 2048² → 2048² | 16× total |
| normalization | `RMS_norm` (F.normalize) + SiLU, no GroupNorm | vae.py:50–64 |
| global ops | attention at 128² only (16384 tokens, 1152 ch) | vae2_2.py:565 |
| output | RGBA float [0,1] → PNG | `process_output` |

Consequence: the historical "Stable-Diffusion tiled VAE" mental model does not
apply directly; this decoder's expensive work is 3D convolutions at T=1.

## V2 — Physical profiling (2048², frozen latent, Contract V)

Real VAE-only measurements (no DiT resident, fresh process, exclusive residency):

| profile | decode | peak device | torch alloc peak | torch reserved peak |
|---|---:|---:|---:|---:|
| untiled 2048 (3D production) | 3.42 s | 16.40 GB | 12.24 GB | 14.55 GB |
| tiled 1536 | 11.33 s | 10.15 GB | 7.18 GB | 9.13 GB |
| tiled 1024 | 13.42 s | 5.45 GB | 3.57 GB | 4.18 GB |
| tiled 512 | 26.02 s | 2.84 GB | 1.41 GB | 2.08 GB |
| untiled 1024 | 0.90 s | 5.15 GB | 3.57 GB | 4.18 GB |

In the full pipeline (DiT resident, historical configuration) the same untiled
decode peaks at **27.19 GB**; see the breakdown below.

### Kernel hotspot ranking (3D production path, untiled, torch profiler)

| rank | kernel class | calls | self time | share |
|---:|---|---:|---:|---:|
| 1 | `aten::slow_conv_dilated3d` | 680 | 1314.6 ms | 31% |
| 2 | `aten::copy_` + direct_copy | 215 370 | 1003.0 + 911.4 ms | 45% |
| 3 | `vol2col` (3D im2col) | 680 | 469.8 ms | 11% |
| 4 | `aten::_slow_conv2d_forward` | 129 | 422.7 ms | 10% |
| 5 | Tensile GEMM (`Cijk_*`) from im2col convs | 624 | ~1.1 s | 26% |
| 6 | `im2col` (2D) | 127 | 93.8 ms | 2% |
| 7 | RMS norm (`linalg_vector_norm`+mul+div) | 554 | ~150 ms | 4% |
| 8 | SiLU | 553 | 27.9 ms | 1% |

(Overlaps exist between the async `aten::` entries and the device kernels they
launch; the ranking is by device time, not additive.)

**RCA:** the 5D CausalConv3d path is decomposed into `vol2col → GEMM → col2im`;
PyTorch never reaches a fused MIOpen convolution for these bf16 3-D shapes.
The 2-D resample convolutions also take the decomposed path with MIOpen's
**naive** solver (`naive_conv_ab_nonpacked_fwd_nchw_*` + `Im2d2Col_v2` + Tensile
GEMM, verified by a standalone probe). The 215 k `copy_` calls come from
`strip_apply` (row strips used to bound the conv workspace) and the surrounding
reshape/clone churn.

## Peak memory RCA — the 9 required questions

1. **Single large activation or many live tensors?** Many, plus allocator
   reservation. At the peak: live torch 13.46 GiB, cached/fragmented 2.27 GiB,
   non-torch 2.79 GiB (MIOpen workspace etc.).
2. **DiT weights resident during decode?** Yes, 6.92 GB in the historical
   configuration. The QIR fused-QKV node additionally pins 1.57 GB of fused
   weight copies that model detach does not see.
3. **Redundant fused-QKV weights?** Yes — 1.57 GB retained after DiT residency
   release (measured: allocated after `free_memory` = 1.57 GB with fusion vs
   0.53–0.57 GB without).
4. **MIOpen workspace?** Yes, ~2.8 GiB of non-torch device memory at peak
   (device peak − torch reserved), consistent with im2col workspace for the
   1152/576-channel convolutions.
5. **PyTorch reserved memory?** Yes, reserved peak 16.1 GB vs 13.8 GB live at the
   2048 peak (2.3 GiB fragmentation/cache; 20.2 vs 13.8 without stage releases).
6. **Temporary FP32 buffers?** No material FP32 activation buffers in this VAE
   (bf16 throughout); RMSNorm upcasts internally but does not materialize the
   whole activation in fp32.
7. **Upsampling activations?** The largest single tensors are the 2048² 288/144
   channel tensors (2.4/1.2 GB bf16) and the 1024² 576-channel tensor (1.2 GB).
8. **Normalization/attention intermediates?** The 128² attention (16384 tokens)
   is modest in FLOPs but its 1152² projections and QKV buffers are live during
   the middle block; RMSNorm intermediates account for ~150 ms, not the peak.
9. **Unnecessary contiguous/clone/cast/copy?** Yes: `strip_apply` copies, the
   `rearrange` of 5D↔4D, and `F.pad` temporaries. Wasted copy-class device time
   is ~1.9 s of the 3.42 s decode.

## Answers to the mission's RCA questions

* The 27.19 GB pipeline peak is **not** a DiT-phase peak (DiT ≈ 9.8–11 GB);
  it occurs during VAE decode and is the sum of VAE live activations,
  PyTorch allocator reservation, MIOpen workspace, VAE weights, and the
  still-resident DiT weights + fused copies.
* The single largest reducible component is the **DiT residency** (6.9–8.5 GB),
  followed by allocator reservation and MIOpen workspace.
* The true VAE-only untiled peak is **16.40 GB** (fresh process), and it can be
  kept there with stage-wise allocator release; no tiling is required for 22 GiB.

## Deliverables produced

`VAE_CONV_SHAPE_INVENTORY.csv`, `VAE_KERNEL_HOTSPOT_RANKING.csv`,
`VAE_MEMORY_TIMELINE.json`, `VAE_PEAK_MEMORY_BREAKDOWN.csv`,
`VAE_BASELINE_SCOREBOARD.csv` (bench/results/qir-kernel-1.2/).
