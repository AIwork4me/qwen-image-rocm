# QIR-KERNEL-1.0 — Executive Summary (EN)

**Hardware actually used:** physical AMD gfx1100 48 GB (W7900 class), ROCm
HIP 7.2.53211, torch 2.10.0+rocm7.2.4, ComfyUI 0.43.0 (`b5a4321`),
comfy-kitchen 0.2.40. RX 7900 XTX 24 GB was **not physically present**.

## What was found

1. **Baseline reproduced.** Frozen Turbo INT8 ConvRot 8-step 1024²:
   9.02 s under the historical 1 s polling protocol, 8.535 s with 0.1 s
   polling (same GPU work); DiT 7.400 s, VAE 0.911 s. BF16 40-step is
   63.85 s vs the historical 55.21 s; the gap is a current-stack BF16 square
   GEMM regression (52 vs ~60 TFLOPS), not attention and not the QIR change.
2. **The INT8 path is already a real INT8 WMMA GEMM.** 192 int8 GEMMs/step at
   ~85 TOPS, no BF16 weight materialization and no repeated weight
   dequantization. The “dequant fusion” hypothesis is falsified for this stack.
3. **Qwen-Image 2.1 is single-stream.** The mission's six-projection dual-stream
   premise does not match `comfy/ldm/qwen_image21/model.py`; the valid fusion is
   to_q/to_k/to_v (3→1). The text/reference prefix is handled by an exact KV
   cache.
4. **Fused QKV is Tier S.** With frozen conditioning, INT8 and BF16 fused QKV
   are bitwise identical at all 8 steps and pixel-identical. Real end-to-end
   DiT: 7.400 → 7.292 s (+1.46%, paired CI [−0.112,−0.055]); total
   8.535 → 8.446 s (+1.04%, CI includes zero). BF16-40 also improves
   (62.413 → 61.547 s DiT, +1.39%; total +1.50%). All are **below the
   pre-registered ≥2% DiT admission gate**, so no production default changed.
5. **Forced CK attention is rejected.** The checkpoint already selects CK int8
   attention for 31/32 blocks; the flag only changes block 0. It saves 1.02%
   DiT but changes the fixed-conditioning trajectory beyond the Tier-N gate
   (final latent max|Δ|=1.09, cosine 0.9967, image LPIPS 0.0246) → Tier R.
6. **2048² is feasible on 48 GB but not on 24 GB.** 45.763 s warm,
   44.19 GB device peak. Fused QKV had no DiT gain at 2048² (−0.44%, mixed).
7. **The baseline itself is not reproducible across processes.** Same
   prompt/seed, two servers: LPIPS median 0.0116, max 0.051, SSIM min 0.9457,
   caused by nondeterministic TE attention across processes. This confounds
   naive image A/B tests and historical “near-lossless” INT8 claims; controlled
   numerical qualification must freeze conditioning.

## Admission / status

- Tier S: fused QKV (INT8 and BF16).
- Tier N: none additionally admitted.
- Tier R: forced CK / fused+CK.
- Performance admission: **NONE_ADMITTED** (S candidate 1.46% < 2% gate; E2E CI
  includes zero; CK combo is Tier R).
- Human quality: **PENDING_HUMAN_REVIEW** (not fabricated).
- Portability: **GUIDE_COMPLETE, PHYSICAL_NOT_QUALIFIED**.
- Scientific research: **COMPLETE** with positive kernel-level evidence and
  retained negative results.

## 24 GB XTX plan (not physically validated)

All-resident weights are already ~24.3 GB (INT8 DiT 6.92 + BF16 TE 16.72 +
VAE 0.64). Required: staged TE (encode then free) or INT8 TE (9.35 GB) plus
independent typography/human gating; 2048² additionally needs ~20 GB of
attention/VAE scratch reduction (chunked attention, VAE tiling, workspace
caps). XTX-Fast-24G and XTX-Fast-INT8TE-24G are the only plausible 24 GB
profiles; XTX-HighRes-24G is NOT_ESTABLISHED and XTX-Quality-24G (BF16 40-step)
is BLOCKED without staging/offload. Every target-hardware step is marked
REQUIRES_PHYSICAL_VALIDATION.

## Evidence

Full Chinese report: `reports/qir-kernel-1.0/FINAL_REPORT_ZH.md`.
Machine verdict: `FINAL_VERDICT.json`. Scoreboards, trajectories, OCR,
mutation tests, profiling and raw run records are under
`bench/results/qir-kernel-1.0/`; code under `bench/qir_kernel/`,
`integrations/comfyui/`, `kernels/rdna3/`, `tests/qir_kernel/`.
