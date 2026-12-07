# INT8 ConvRot Source-Level RCA (Qwen-Image 2.1, ComfyUI 0.43.0)

All claims below are tied to the pinned source and to the actual GPU trace in
`profiles/base8` / `profiles/fused8` (one cached denoising step, 32 blocks,
M=4096 target rows). The checkpoint is
`qwen_image_2.1_turbo_int8_convrot.safetensors`
SHA256 `8144a018…e967314c` (verified).

## 1. Checkpoint metadata (read directly from the safetensors header)

- 192 linear layers carry `comfy_quant = {"format":"int8_tensorwise",
  "convrot":true, "convrot_groupsize":256}`.
  - 128 layers: int8 weight `[4096,4096]` (to_q/to_k/to_v/to_out per block)
  - 32 layers: int8 `[24576,4096]` (`img_mlp.gate_up`)
  - 32 layers: int8 `[4096,12288]` (`img_mlp.out`)
  - every quantized layer has an FP32 per-output-row scale `[N,1]`
- `img_in` is BF16 `[4096,64]`; `txt_in.in_layer` / `txt_in.out_layer` are BF16
  `[4096,4096]`; the 32 blocks' attention also embed
  `comfy_attention.config` (blocks 1–31) selecting `comfy_kitchen_int8`.
- No BF16 copy of any quantized weight is stored in the checkpoint.

## 2. Loader path

`comfy/ops.py::_load_quantized_module` (lines ~1253–1430) pops `weight`,
`weight_scale`, `comfy_quant`; for `int8_tensorwise` it records
`scale`, `convrot`, `convrot_groupsize` and wraps the int8 tensor in a
`QuantizedTensor` with layout `TensorWiseINT8Layout` (`comfy/quant_ops.py`).
The module's `layout_type` is set; no dequantization happens at load time.

## 3. Compute path

`comfy/ops.py::mixed_precision_ops.Linear.forward` (~1500–1560):
- if the input is not already quantized and `quantize_input` is true, it
  calls `QuantizedTensor.from_float` (dynamic per-row activation quantization);
- calls `F.linear(qin, qw, bias)`, dispatched by
  `comfy_kitchen.tensor.int8.TensorWiseINT8Layout` to
  `comfy_kitchen.int8_linear`;
- the HIP backend fuses ConvRot activation rotation + quantization +
  the INT8 WMMA GEMM + rowwise scale + BF16 epilogue.
- `_full_precision_mm` is false for this checkpoint, so the
  `weight.dequantize()` branch is not taken.

GPU evidence (one cached step): the only heavy kernel is
`comfy::hip_backend::gemm_wmma_kernel<MmaInt8, EpiRowwise, bfloat16_t, ...>`,
192 calls, 673.6 ms (73% of the 926 ms step), plus
`convrot_quant_fused_kernel` (52.5 ms). There is no large BF16 GEMM in the
step trace, and no full-weight dequantization kernel.

## 4. Answers to the eight questions

1. **Is INT8 matrix computation actually used?** Yes. INT8 weights ×
   dynamically quantized INT8 activations, int32 accumulation, fused rowwise
   scale; 192 INT8 WMMA GEMMs per step.
2. **What is still BF16 GEMM?** `img_in` (64→4096) per step; `txt_in`
   (4096→4096, twice) and time/final projections run once per request (prefix
   pass), not per cached step. They are small relative to the block GEMMs.
3. **Is a full BF16 intermediate weight materialized?** No. The resident
   weight is the int8 `QuantizedTensor`; the full-precision path is disabled
   for this checkpoint.
4. **Is dequantization repeated per Linear?** There is no weight
   dequantization in the GEMM path. What *is* repeated per Linear call is the
   activation rotation + quantization (the `convrot_quant_fused_kernel`,
   52.5 ms/step). QKV uses the same input three times, so this work is
   duplicated three times; QIR's fused QKV removes two of the three copies.
5. **How do scale and rotation participate?** The weight is stored rotated
   (groupwise Hadamard, group 256) and quantized per output row with an FP32
   scale `[N,1]`. The activation is dynamically rotated per row, quantized to
   int8, and multiplied by the int8 weight; the int32 accumulator is scaled by
   `activation_scale[row] * weight_scale[col]` in the epilogue and written as
   BF16.
6. **Which intermediates/copies can be removed?** (a) the two redundant
   QKV activation rotations/quantizations — removed by fused QKV (bitwise
   identical, see K02); (b) the prefix-KV `torch.cat` per block (~9 ms/step,
   1%); (c) no weight dequantition buffer exists to remove.
7. **Where does INT8's gain come from?** Both memory and compute: half the
   weight bytes (−6.7 GB runtime VRAM in the historical W7900 lab, consistent
   with our ~26 GB torch-resident measurement) and an INT8 WMMA GEMM measured
   at ~85 TOPS vs the current BF16 path at ~52 TFLOPS. It is not a
   “dequantize-then-BF16” trick.
8. **Why did CK attention add nothing on the INT8 path?** The checkpoint
   itself selects `comfy_kitchen_int8` attention in blocks 1–31 via embedded
   `comfy_attention.config`; block 0 has no config and falls back to the global
   `attention_pytorch` (AOTriton flash). `--use-ck-attention` therefore only
   changes block 0: measured 7.40 s → 7.32 s DiT (≈1.1%), and it changes the
   fixed-conditioning trajectory beyond the pre-registered Tier-N threshold
   (final-step latent max |Δ| 1.09, cosine 0.9967). It is a Tier-R change, not
   a free speedup.

## 5. Source locations

| What | Location (pinned ComfyUI 0.43.0) |
|---|---|
| 2.1 attention QKV projections | `comfy/ldm/qwen_image21/model.py:77-79` |
| 2.1 attention forward / CK rms_rope | `comfy/ldm/qwen_image21/model.py:84-111` |
| fused SwiGLU gate/up | `comfy/ldm/qwen_image21/model.py:53-69` |
| fused AdaLN / gated residual | `comfy/ldm/qwen_image21/model.py:119-135` |
| exact prefix KV cache | `comfy/ldm/qwen_image21/model.py:237-305, 429-518` |
| int8 loader / convrot params | `comfy/ops.py:1253-1430` |
| quantized Linear forward | `comfy/ops.py:1470-1570` |
| layout registry | `comfy/quant_ops.py:180-290` |
| Comfy Kitchen int8 API | `comfy_kitchen.int8_linear`, `tensor/int8.py` |
