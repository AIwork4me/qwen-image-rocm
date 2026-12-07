# H06 — High-performance Low-memory VAE Optimization

Status: **PASS_WITH_DECLARED_LIMITS**.
Two Tier-S memory profiles reach 22 GiB and 16 GiB with the **untiled**
(pixel-identical) decoder; a Tier-S kernel specialization makes the decoder
35–39% faster. MIOpen solver tuning and a better-than-historical tiled decoder
remain open (declared below).

## H06-A — Residency first (no math change)

`QIRVAEDecode` (opt-in node) releases the DiT before decoding:

* `mm.free_memory(1e32)` unloads the current models, `gc.collect()`,
  `torch.cuda.empty_cache()`.
* stage hooks call `torch.cuda.empty_cache()` between decoder stages
  (`QIR12_VAE_STAGE_EMPTY=1`).
* the fused-QKV copies cached on Attention modules are a known blind spot of
  model detach (1.57 GB); the `QIR12_DROP_FUSED=1` path frees them but breaks
  reuse because the QIR fusion node has already discarded the source weights.
  It is therefore **not** enabled in the admitted profiles (declared limitation,
  with the eviction-capable fusion design in the upstream package).

Ablation at 2048² (all untiled, pixel-byte identical to the reference):

| arm | peak device | VAE time | exact |
|---|---:|---:|---:|
| VR01 DiT+VAE resident (historical) | 27.19 GB | 3.42 s | yes |
| VR06 exclusive residency | 20.72 GB | 3.43 s | yes |
| + VS01 stage empty_cache | 18.96 GB | 3.44 s | yes |
| + no fused weights (VR05 partial) | 16.58 GB | 3.45 s | yes |
| + VC-T1 conv2d (below) | 18.96 GB (fused) / 16.25 GB (no fusion) | **2.21 s** | yes |

**22 GiB profile:** 18.96 GB = **17.66 GiB** ≤ 22 GiB. **16 GiB profile:**
16.25 GB = **15.13 GiB** ≤ 16 GiB. Both are stable over consecutive images
(16.576–16.577 GB over 3 rounds).

## H06-B — MIOpen / convolution

Real finding: the decoder never reaches a fused MIOpen conv for bf16. The 5D
convs decompose to `vol2col+GEMM+col2im`; the 2D convs use MIOpen's **naive**
solver (`naive_conv_ab_nonpacked_fwd_nchw_*`). MIOpen find/benchmark tuning was
attempted but not completed inside the mission window (a standalone find on
production shapes exceeds the per-run budget and must be done once per
GPU/MIOpen/shape with a persisted find-db). Status: **BLOCKED_TIMEBOX**, not a
correctness failure. `MIOPEN_FIND_MODE`, solver sweep, workspace cap and a
persistent find-db are specified in `docs/qir-kernel-1.2/VAE_MIOPEN_PLAN.md`.

## H06-C/D — The winning specialization: T=1 CausalConv3d → 2D

The Qwen-Image 2.1 latent is a single frame. Every `CausalConv3d` therefore has
`T=1` and `kernel_t=1`; its 5D convolution is a 2D convolution over
`[B,C,H,W]`. The opt-in `QIR12_VAE_CONV2D=1` path runs exactly that 2D
convolution and re-inserts the singleton temporal axis.

* Numerics: **pixel-byte identical** to the untiled 3D reference at 1024² and
  2048², across rounds (`VAE_NUMERICAL_SCOREBOARD.csv`).
* Speed: 2048² 3.42 → **2.21 s (−35.4%)**; 1024² 0.90 → **0.55 s (−39.2%)**.
* Memory: same or lower (no vol2col buffers).

This is the T=1 specialization of the real architecture, not a switch of
sampling settings; it changes no model weight and no arithmetic.

## H06-E — Memory/performance Pareto (2048², Contract V)

| budget | profile | peak | VAE | exact | verdict |
|---|---|---:|---:|---:|---|
| 48 GB | untiled 3D, keep | 27.19 GB | 3.42 s | yes | reference |
| 24 GiB | untiled, exclusive | 20.72 GB | 3.43 s | yes | PASS |
| 22 GiB | untiled + exclusive + stage + conv2d | 18.96 GB | 2.21 s | yes | **ADMITTED** |
| 16 GiB | same, XOR-only (no fused QKV) | 16.25 GB | 2.21 s | yes | **ADMITTED** |
| 12 GiB | tiled 1536 | 10.15 GB | 11.33 s | no (Tier R gate) | memory-only |
| 8 GiB | tiled 1024 | 5.45 GB | 13.42 s | no (Tier R gate) | memory-only |
| 4 GiB | tiled 512 | 2.84 GB | 26.02 s | no (Tier R gate) | memory-only |

### Honest cost of the memory profiles

* Every image after the first pays a **DiT reload ≈ +1.0 s** on this host
  (measured as the round-1 first-step inflation / total wall difference).
* Single-image latency is unchanged (the DiT is released only after sampling).
* The 16 GiB profile gives up Fused-QKV (≈ +1% DiT time at 2048²) to avoid the
  1.57 GB fused-weight residual.
* Continuous generation, including the reload, is measured in H09's soak.

## H06-F — Numerical and seam qualification

The untiled profiles and the conv2d specialization are bitwise identical to the
reference at both resolutions (three checks: node hash, PNG pixel hash, direct
array equality).

Historical tiled VAE under the **pre-registered QIR-1.2 N_MEMORY gate**
(SSIM ≥ 0.999, PSNR ≥ 45 dB, LPIPS ≤ 0.01, seam ≤ 2/255):

| tile | PSNR | SSIM | LPIPS | seam max | gate |
|---|---:|---:|---:|---:|---|
| 1536 | 47.41 | 0.99786 | 0.00092 | 0.118 | **FAIL (SSIM + seam)** |
| 1024 | 46.33 | 0.99698 | 0.00180 | 0.114 | FAIL |
| 512 | 40.81 | 0.99276 | 0.00653 | 0.224 | FAIL |

The historical "tiled 1536 = Tier N/Memory" was therefore **not inherited**;
under the stricter pre-registered gate it is Tier R (memory-only research).
Since untiled now fits 16 GiB, tiling is only needed below that, and it must be
improved (halo-aware, non-overlapping ownership, hybrid stages) before any
quality claim.

## Open items (declared)

1. MIOpen find-db / solver sweep (BLOCKED_TIMEBOX) — expected additional
   conv speedup and/or workspace reduction.
2. Eviction-capable fused QKV (rebuildable from CPU) to combine 16 GiB with the
   fused path.
3. Human review of tiled variants — not admitted, so not requested yet.
