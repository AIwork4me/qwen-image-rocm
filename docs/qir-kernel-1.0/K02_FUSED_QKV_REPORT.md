# K02 — Dual-Stream Fused QKV (re-scoped to the real Qwen-Image 2.1 model)

## 1. Source audit result — the mission premise does not match 2.1

The brief describes Qwen-Image's dual-stream attention with six projections
(`to_q/k/v` for image, `add_q/k/v` for text). The pinned ComfyUI 0.43.0
Qwen-Image **2.1** implementation is a **single-stream** joint sequence
(`comfy/ldm/qwen_image21/model.py:77-111`): text, references and image tokens
are concatenated, and one `Attention` module owns `to_q`, `to_k`, `to_v`.
There are no `add_*` projections. Text/reference rows are handled by an exact
prefix KV cache (t=0 modulation, causal text segment), so from step 2 only the
image rows are recomputed.

Therefore the valid fusion is **three GEMMs → one GEMM on the single stream**
(not six → two). The mission's S0/S1/S2/S3 image/text/dual matrix is
`NOT_APPLICABLE` for this model; the executed matrix is:

| ID | Configuration | Result |
|---|---|---|
| S0 | frozen baseline | reference |
| S1 | fused single-stream QKV (INT8) | **Tier S**, 1.46% DiT |
| S1-BF16 | fused single-stream QKV (BF16) | **Tier S**, 1.18% DiT |
| S2 | + forced CK attention (block 0) | 2.57% DiT but **Tier R** (rejected) |

## 2. Implementation

`integrations/comfyui/qir_fusion/__init__.py` (inert unless
`QIR_FUSE_QKV=1`):
- locates each block's `to_q/to_k/to_v`;
- INT8: concatenates the int8 `_qdata` and per-row FP32 `scale` of the
  `TensorWiseINT8Layout` weights along the output dimension, preserving
  `convrot`/`convrot_groupsize`; the resulting `QuantizedTensor` is consumed by
  the same `comfy_kitchen.int8_linear` path;
- BF16: concatenates the BF16 weights and calls one `F.linear`;
- splits the result with zero-copy views, then runs the **unchanged**
  `rms_rope`, attention, attention-output projection and prefix-cache logic;
- default `replace` mode frees the three source weights after the build.

The node does not modify any ComfyUI source file. Revert by unsetting
`QIR_FUSE_QKV`; no model file is rewritten.

## 3. Numerical qualification (real weights, real shapes)

Frozen text conditioning and the same initial noise across two independent
server processes:

| Comparison | Bitwise inputs | Bitwise outputs | Pixels |
|---|---|---|---|
| INT8 fused vs INT8 baseline | 8/8 steps | 8/8 steps | identical (MAE 0, PSNR ∞, SSIM 1.0) |
| BF16 fused vs BF16 baseline | 8/8 steps | 8/8 steps | identical (MAE 0, PSNR ∞, SSIM 1.0) |

This is stronger than expected: concatenating the output dimension does not
change the K-reduction order of the selected kernels, so each output row is
reproduced bit-for-bit. **Tier S** for both precisions under fixed conditioning.

Under the normal pipeline, the Qwen3-VL text encoder is not reproducible across
processes: the frozen baseline vs itself yields LPIPS 0.003–0.051
(median 0.0116), SSIM 0.946–0.997, and different pixels for the same
prompt/seed. Fused-vs-baseline is inside that noise floor (LPIPS median 0.0102).
The pixel differences in a normal A/B are therefore attributable to the
baseline TE nondeterminism, not to the fusion. This is documented as a
reproducibility finding (K05) and is why the controlled frozen-conditioning
experiment is the primary numerical evidence.

## 4. Performance (paired, same prompt × seed, 3×3)

| Config | DiT median | Δ DiT | paired 95% CI | total median | Δ total |
|---|---:|---:|---|---:|---:|
| REF-TURBO-INT8-8 | 7.400 s | — | — | 8.535 s | — |
| QIR-S1-FUSED-QKV | 7.292 s | **+1.46%** | [−0.112,−0.055] s | 8.446 s | +1.24% (CI includes 0) |
| REF-TURBO-BF16-8 | 12.507 s | — | — | 13.840 s | — |
| QIR-S1-FUSED-QKV-BF16 | 12.358 s | **+1.18%** | [−0.195,−0.141] s | 13.829 s | +0.10% (CI includes 0) |

Kernel attribution (INT8 cached step): QKV GEMM 174.9 → 158.4 ms
(9.4% faster); activation rotate+quantize 62.8 → 52.5 ms; 192 → 128 GEMM
launches; step 925.7 → 910.2 ms; GPU busy 98.9% → 99.1%.

**Admission:** the pre-registered QIR performance gate requires ≥2.0% warm DiT
median improvement with a paired CI excluding zero. The DIТ improvement is
statistically clear but **1.46% < 2.0%**, and the client-E2E CI includes zero.
QIR-S1 is therefore **not admitted as a production default**; it is a verified
Tier-S research candidate. The 2.57% fused+CK combination fails the numerical
gate and is Tier R.

## 5. Reproduce

```bash
# baseline
python -m bench.linux_w7900 run --experiment REF-TURBO-INT8-8 --date my-baseline
# fused
python -m bench.linux_w7900 run --experiment QIR-S1-FUSED-QKV --date my-fused
# controlled numerical A/B (frozen conditioning)
python -m bench.qir_kernel.trace_run --unet qwen_image_2.1_turbo_int8_convrot.safetensors \
  --cond-path cond/p1_s42.pt --trace-dir traces/base --image out/base.png \
  --log out/base.log --record out/base.json
python -m bench.qir_kernel.trace_run --unet ... --cond-path cond/p1_s42.pt \
  --env QIR_FUSE_QKV=1 --trace-dir traces/fused --image out/fused.png ...
```
