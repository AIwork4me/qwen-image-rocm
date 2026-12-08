# Q23 — Singleton Conv3D → Conv2D VAE Integration Contract

## Mathematical equivalence

For a `CausalConv3d` call with:

* input `T=1`;
* after ComfyUI's `autopad="causal_zero"` truncation, effective temporal
  kernel `T=1`;
* temporal padding `0`, `padding_mode="zeros"`;
* any temporal stride/dilation (T=1 output is unaffected);
* identical spatial stride/dilation/groups, bias, dtype and device;

the 3D convolution is exactly the 2D convolution on the squeezed tensors. This
is a geometry equivalence, not a BF16-only mathematical fact. Product admission
is deliberately narrower: Linux + HIP + BF16 + W7900 reference + inference.

## Integration point

`comfy.ops.disable_weight_init.Conv3d._conv_forward` (the same point as the
upstream PR #17906 patch). ComfyUI calls it from
`forward_comfy_cast_weights` inside `CastBiasWeightContext`, so the path:

* uses the cast/dequantized `weight` and `bias` supplied by ComfyUI;
* respects `cast_bias_weight`, weight patches, offload, model reload;
* refuses `QuantizedTensor` weights;
* falls back to the original Conv3D for every non-eligible call;
* is reversible (`uninstall()`), and refuses to double-specialize when the
  native upstream path is already present.

## Runtime guard

| Condition | Required | If not met |
|---|---|---|
| Linux + HIP + CUDA tensor | yes | refuse install / fallback |
| dtype == weight dtype == BF16 | yes | Conv3D fallback |
| input T == 1 and weight T >= 1 | yes | Conv3D fallback |
| padding tuple len 3, padding[0] == 0 | yes | Conv3D fallback |
| padding_mode == zeros | yes | Conv3D fallback |
| not QuantizedTensor | yes | Conv3D fallback |
| no extra args/kwargs | yes | Conv3D fallback |
| training mode | no (fallback) | Conv3D fallback |
| W7900 48GiB stack | for `auto` | `on` requires explicit research ack |

## Observed dispatch

512² latent: 219 `conv2d` receipts, 0 fallbacks; T=2 operator test falls back
to Conv3D without error (GPU test). Actual-dispatch receipts are JSONL and
include input/weight shapes, stride, padding, dilation, groups, dtype, bias.

## Numeric result

At 512², stock vs Conv2D decode was full-float bitwise equal, all 6 decoder
stage hashes equal, uint8 equal, and the VAE-only/full combined pipeline pixel
hash equal to baseline. 1024/1536/2048 results are recorded in
`bench/results/qir-kernel-2.1/q23_vae/VAE_FLOAT_OUTPUT_COMPARISON.json`.
