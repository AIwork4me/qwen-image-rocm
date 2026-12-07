# F01 — Conv3D → Conv2D Scientific Equivalence (final PR #11 code)

Tested source: `dfdb37d1513c3e2d6a61e1d7b1ff8dec4674677f` (PR #11 head).
Runtime: ComfyUI pin `b5a4321`, `qir12_lab` guard `singleton_conv2d_eligible`
(SHA-256 `6619071e…f8b8`), W7900 gfx1100, ROCm 7.2.4, PyTorch 2.10.0.

## Contract

The research path remains opt-in and explicitly unqualified:
`QIR12_VAE_CONV2D=1` requires `QIR12_ALLOW_UNQUALIFIED=1`.
The guard rejects CPU, grad/training, cast/patch weights, cache, T>1, kt>1,
non-BF16, non-5D, non-zero temporal padding, non-zeros padding mode and
non-CUDA tensors. It never changes the model, checkpoint or state_dict.

## Actual dispatch (real 2048²/1536²/1024² decodes)

| Resolution | Guard calls | Eligible | Actual Conv2D fast path | Fallbacks | Rejection reasons |
|---:|---:|---:|---:|---:|---|
| 1024² | 378 | 378 | 378 | 0 | none |
| 1536² | 804 | 804 | 804 | 0 | none |
| 2048² | 1360 | 1360 | 1360 | 0 | none |

The guard is not over-conservative for the real Qwen-Image 2.1 image decoder:
every CausalConv3d call in the single-frame path is eligible. A/B profiler
comparison shows 680 `slow_conv_dilated3d` + 680 `vol2col` calls on the baseline
and 809 native Conv2D calls on the research path at 2048².

## Numerical result

| Res | Raw float bitwise | Decoder stages bitwise | Pixel bytes | PSNR | SSIM | Alpha |
|---:|---|---|---|---:|---:|---|
| 1024² | YES | 9/9 stages | exact | ∞ | 1.0 | exact |
| 1536² | YES | 9/9 stages | exact | ∞ | 1.0 | exact |
| 2048² | YES | 9/9 stages | exact | ∞ | 1.0 | exact |

The output is RGBA; alpha was compared independently and is bitwise equal.
No NaN/Inf. This is stronger than the pre-registered numerical contract, which
allowed a BF16 tolerance. The contract distinguishes:
mathematical equivalence (proved by source semantics and FP64 reference),
raw float bitwise equality (observed), and uint8 pixel equality (observed).

## Fallback and negative tests (15/15)

Real GPU tests pass for: plain BF16 T=1 kt=1 (fast path), no-bias,
spatial stride/dilation/groups, non-contiguous input; and correctly fall back
for T>1, T=1 kt>1, cache_x, cache_list, FP16, FP32, weight_function,
comfy_cast_weights, CPU, training mode and grad-enabled execution.
The CPU fallback is fail-closed and matches the original Conv3D output.

## Verdict

`FLOAT_BITWISE_EXACT` for the Qwen-Image 2.1 WanVAE BF16 single-frame path.
`RESEARCH_ONLY` admission remains in force: this is not a production default,
not a Tier-S claim, and not validated for video, other dtypes or other GPUs.
