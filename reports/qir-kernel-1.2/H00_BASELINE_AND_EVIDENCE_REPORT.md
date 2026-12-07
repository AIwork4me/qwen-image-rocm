# H00 — Scientific Evidence Closure & Fresh Baseline

Status: **PASS**.

## Repository and environment

* Repo: `https://github.com/AIwork4me/qwen-image-rocm`, origin main
  `acc318f`, PR #10 **open** (head `34172c8`), PR #9/#8 open. The QIR-1.2 branch
  `mission/qir-kernel-1.2-attention-vae-scientific-closure` is stacked on PR #10.
* Host: AMD EPYC 9334, 128 threads, 503 GiB RAM; NFS `/workspace` (25 GB, 2.3 GB
  free, write/lock-verified), local raw storage `/opt/work/qir12`.
* GPU: gfx1100 W7900-class, 96 CU, 1760 MHz, 51,522,830,336 B (47.98 GiB),
  BDF `0000:23:00.0`.
* Stack: ROCm 7.2.4 userspace / 7.1.3 driver, torch 2.10.0+rocm7.2.4, ComfyUI
  `b5a4321` (0.43.0), comfy-kitchen 0.2.40, Triton 3.6.0+rocm7.2.4.
* Contract C: **NOT_ESTABLISHED** (no OpenVINO runtime; `import openvino`
  fails). Frozen conditioning is used for Contracts A/B; it is not presented as
  fresh-prompt E2E.

Full details in `campaign/qir-kernel-1.2/ENVIRONMENT_LOCK.json`.

## Evidence reconciliation

The prior-report audit is in `QIR11_EVIDENCE_RECONCILIATION.md` (10 errata:
soak units, soak 2048 tiled config, NOT_RUN attribution, NaN JSON, 87.59 ms vs
TOPS, tiled cost arithmetic, Contract B definition, CTA_K source audit, baseline
reproduction, Tier-S scope).

## Fresh baseline (3 seeds, paired, frozen conditioning, pixel checks)

| profile | resolution | cached step (median) | DiT 8-step | VAE | client wall | peak device |
|---|---:|---:|---:|---:|---:|---:|
| original INT8 | 1024² | 918.0 ms | 7.401 s | 0.911 s | 8.528 s | 13.59 GB |
| **QIR-SAFE 1.1** | 1024² | **874.0 ms** | **7.054 s** | 0.912 s | 8.235 s | 13.54 GB |
| original INT8 | 2048² | 5158.0 ms | 41.377 s | 3.416 s | 45.660 s | 27.19 GB |
| **QIR-SAFE 1.1** | 2048² | **5008.0 ms** | **40.193 s** | 3.417 s | 44.633 s | 26.69 GB |

Base vs safe images are **pixel-byte identical** for all 3 seeds at both
resolutions. The historical QIR-1.1 numbers (874 ms / 7.054 s / 5008–5009 ms /
40.198 s / 3.417 s) are reproduced within 1 ms and 1 GB (allocator state).

## Frozen datasets

* Conditioning `p1-zh-scene` (1×52×4096, fp32), `p2-en-scene`, `p3-poster-text`;
  manifest + SHA256 in `FROZEN_CONDITIONING_MANIFEST.json`.
* Real sampler latents at 1024² (1×64×64×64) and 2048² (1×64×128×128) from the
  QIR-SAFE 1.1 profile, seed 42; manifest in `FROZEN_LATENT_MANIFEST.json`.
  These drive every Contract-V measurement and reproduce the reference pixels.

## Contracts v2

`QUALITY_CONTRACT_V2.json` was written before any H01+ candidate result:
Tier S (bitwise operator/trajectory/RGB), Tier N (inherited latent gate + image
metrics), N_MEMORY (SSIM/PSNR/LPIPS/seam/OCR), 22 GiB budget, BF16
non-inferiority protocol, performance gates. No threshold was relaxed after
measurement.
