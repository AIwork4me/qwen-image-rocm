# GPU00 — Research Closure, Framework Foundation & Baseline Freeze

## 1. Environment (verified)

| Item | Value |
|---|---|
| GPU | AMD Radeon Graphics, gfx1100, 48 GiB, 96 CU / 48 WGP, UUID 32306365-3062-6639-6364-353061386332 |
| L2 | 6 MiB (plus Infinity Cache) |
| Driver / userspace | 7.1.3.31500000 / ROCm 7.2.4, HIP 7.2.53211-97f5574fe2 |
| PyTorch | 2.10.0+rocm7.2.4.git3d3aa833 |
| ComfyUI | 0.43.0, commit b5a432157de6b8884f81104cd02926adf4d597e4 |
| comfy-kitchen | 0.2.40 |
| CPU | AMD EPYC 9334 32-core |
| Storage | NFS4 25 GiB, 2.3 GiB free at start; write/atomic-publish test PASS |

## 2. Fresh baseline (frozen conditioning, Contract A/B)

| Profile | DiT | Cached step | VAE | Pipeline | Device peak |
|---|---:|---:|---:|---:|---:|
| REF-TURBO-INT8-8 1024² | 7.400 s | 918 ms | 0.911 s | 8.311 s | 13.59 GB |
| REF-TURBO-INT8-8 2048² | 41.393 s | 5.157 s | 3.416 s | 44.809 s | 27.19 GB |
| REF-TURBO-BF16-8 1024² | 12.524 s | 1.554 s | 0.911 s | 13.435 s | 20.26 GB |
| REF-BF16-40 1024² | 62.341 s | 1.559 s | 0.912 s | 63.253 s | 20.22 GB |

INT8 1024² reproduces 1.0 exactly (7.400 s). BF16 40-step reproduces within 0.1%
(62.341 vs 62.413 s). Historical 9.02 s / 8.535 s polling differences are excluded.

## 3. What changed vs 1.0

- Added the QIR-1.1 kernel lab, correctness-first autotune, mutation gate, ledgers.
- New INT8 GEMM kernel (`kernels/rdna3/qir_gemm.hip`) with XOR LDS, tile sweep,
  dual-M and 256-row variants, and deliberate mutation configs.
- Fixed the QIR-1.0 sweep layout checker (bf16 decoded as float).
- CPU-TE architecture removes the BF16 TE from GPU residency: device peak drops
  from the historical 27.6 GB to 13.59 GB at 1024² (TE weights are 17.5 GB, so
  they are provably not resident).

## 4. Gate

PASS — baseline is frozen, two independent processes per core profile, identity
hashes recorded. Contract C remains NOT_ESTABLISHED.
