# RX 7900 XTX 24 GB — Memory Budget Analysis

**Status:** W7900 (48 GB) measured; RX 7900 XTX is a migration analysis, not a
physical qualification. No RX 7900 XTX was present in this campaign.

## 1. Measured weight residency (W7900, same gfx1100 arch)

| Component | File size | Loaded residency (server log) |
|---|---:|---:|
| INT8 ConvRot DiT | 7.26 GB | 6.92 GB |
| BF16 text encoder | 17.53 GB | 16.72 GB |
| VAE | 0.68 GB | 0.64 GB |
| **Total (all resident)** | **25.47 GB** | **24.28 GB** |

The all-resident weight set alone is ~24.3 GB, before any activation, attention
scratch, GEMM workspace or allocator overhead. A 24 GB card cannot run this
resident set; the historical 31 GB W7900 peak is consistent.

## 2. Measured peaks

| Config | Resolution | torch peak | device peak (sampled) | Notes |
|---|---:|---:|---:|---|
| REF-TURBO-INT8-8 | 1024² | 26.25 GB | 27.2–30.7 GB | all weights + 1024 activations |
| REF-TURBO-INT8-8 | 2048² | 29.99 GB | 44.2 GB | device peak includes non-torch attention/GEMM scratch; torch peak under-reports |
| QIR-S1-FUSED-QKV | 2048² | 29.99 GB | 43.9 GB | no extra weight residency from fusion |

The 2048² case needs ~44 GB of device memory in this stack. 24 GB requires
both a smaller resident weight set and a reduction of non-torch scratch.

## 3. Required levers for 24 GB

1. **Staged text encoder (mandatory).** Encode prompt/reference conditioning,
   then free the TE before loading the DiT; reload TE only for a fresh prompt.
   This removes ~16.7 GB (BF16 TE) from the denoise residency. It is a
   scheduling change, not a precision change.
2. **INT8 TE or smaller TE is the only way to keep TE+DiT resident.**
   INT8 ConvRot TE is 9.35 GB on disk vs 17.53 GB BF16. 9.35+7.26+0.68 =
   17.3 GB, leaving ~6.7 GB for activations/scratch. The historical Windows
   verdict rejected INT8 TE for Chinese typography, so it **must** be
   independently quality-gated (this campaign runs a 1024²/2048² check but the
   human verdict remains pending).
3. **Attention/GEMM workspace reduction for 2048².** The measured device peak
   exceeds torch's allocator peak by ~14 GB at 2048²; the biggest contributor is
   the O(S²) attention path at S=16384 (CK int8 attention workspace + q/k/v
   quant buffers) and the VAE decode. Options: CK chunked attention, smaller
   attention batches, VAE tiling, explicit workspace caps. These change
   performance and may change numerics; each needs qualification.
4. **No duplicate fused weights.** QIR replace mode keeps weight residency
   unchanged; duplicate mode (+1.6 GB INT8) is forbidden on 24 GB.
5. **VAE staged residency.** The VAE is only needed after denoising; loading it
   after the DiT and freeing it before the next request saves 0.64 GB.
6. **Allocator headroom.** Keep ≥1.5–2 GB free for the ROCm/HIP allocator,
   hipBLASLt/comfy-kitchen workspaces, and fragmentation. A 24 GB budget should
   target ≤22 GB steady-state.

## 4. 24 GB profiles (candidates, REQUIRES_PHYSICAL_VALIDATION)

| Profile | Config | Expected residency | Status |
|---|---|---|---|
| XTX-Fast-24G | Turbo INT8, 8-step, staged BF16 TE (free before DiT), 1024² | DiT 7 GB + act ~4–6 GB + VAE 0.64 GB | feasible on paper; TE staging latency +17 GB reload on fresh prompts; REQUIRES_PHYSICAL_VALIDATION |
| XTX-Fast-INT8TE-24G | Turbo INT8 + INT8 TE resident, 1024² | 17.3 GB weights + act | only profile that keeps TE+DiT resident; typography quality gate mandatory; historically risky |
| XTX-HighRes-24G | 2048², INT8 TE + staged TE + attention workspace cap/VAE tiling | >24 GB in the measured 48 GB stack at 2048² (44 GB peak); needs ≥20 GB scratch reduction | **NOT_ESTABLISHED**; likely requires CK chunked attention or CPU offload of attention |
| XTX-Quality-24G | BF16 40-step + BF16 TE | 14.2+17.5+0.68 GB weights alone >24 GB | **BLOCKED** without staged/offloaded BF16 TE+DiT; staged BF16 would be very slow |

No RX 7900 XTX physical result is claimed. W7900 measurements are a proxy only.

## 5. Empirical 24 GB proxy experiments

Measured on the 48 GB W7900 (proxy only; not a physical 24 GB result):

| Configuration | 1024² device peak | 2048² device peak | notes |
|---|---:|---:|---|
| INT8 TE + INT8 DiT + fused QKV | **18.5–20.8 GB** | **35.7–35.9 GB** | 1024² fits under 24 GB with ~3–5 GB headroom; 2048² still >24 GB; typography human gate mandatory |
| BF16 TE + INT8 DiT + fused QKV | 27.6 GB | 43.8–44.2 GB | BF16 TE alone is 16.7 GB |
| BF16 TE + `--lowvram` + fused QKV | **9.4–10.1 GB** | NOT_RUN | fits easily, but fresh-prompt TE reload costs 14–25 s; warm cached prompt 8.41 s |

Measured outcomes:
- **INT8 TE + fused QKV, 1024²:** 18.5–20.8 GB device peak, 8.42–8.74 s warm;
  the only all-resident profile that fits 24 GB with headroom.
- **INT8 TE, 2048²:** 35.7–35.9 GB device peak, 45.4–46.1 s warm; still
  >24 GB. A 24 GB HighRes profile needs roughly another 12–14 GB of scratch
  reduction (chunked attention/VAE tiling).
- **BF16 TE + `--lowvram`, 1024²:** 9.4–10.1 GB device peak and 8.41 s warm
  cached prompt, but a fresh prompt pays 14–25 s of TE reload. This is the
  safest 24 GB capacity path, at a latency cost on prompt changes.
- `--lowvram` is an allocator/offload proxy measured on 48 GB; it is **not**
  equivalent to a physical 24 GB RX 7900 XTX.
