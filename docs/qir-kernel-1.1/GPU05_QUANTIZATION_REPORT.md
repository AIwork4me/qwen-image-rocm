# GPU05 — Activation Rotation, Quantization & Epilogue

## Contract preserved

The QIR-1.1 handler replaces **only the GEMM**. Activation rotation and dynamic
per-row INT8 quantization still go through comfy-kitchen `_rotate_quant_int8`:
ConvRot group 256, Hadamard butterflies, rowwise FP32 scale, INT8 saturation.
Weights remain the checkpoint's INT8 `TensorWiseINT8Layout` with `convrot=true`,
per-output-row FP32 scale. Accumulation is INT32; the epilogue is
`float(acc) * scale_a[row] * scale_b[col]` (left-to-right) then BF16.

No BF16 weight dequantization exists or was introduced. No scale/rounding/layout
change; no stochastic rounding.

## A0/A1/A2 ablation (1024², p1, 3 seeds, AB/BA)

| Arm | QKV GEMMs | Activation quant | cached step | DiT | Δ DiT | pixels |
|---|---:|---:|---:|---:|---:|---|
| A0 | 3 | 3 | 917.5 ms | 7.400 s | — | ref |
| A1 Fused QKV | 1 | 1 | 905.0 ms | 7.2935 s | +1.44% | identical |
| A2 Fused QKV + XOR | 1 | 1 | 873.5 ms | 7.050 s | **+4.73%** | identical |

The 1.44% comes from removing two repeated activation rotations/quantizations and
two launches; the remaining 3.3% is the XOR GEMM. They are additive and bitwise.

## Kernel-level quantization cost

- 1024²: `convrot_quant_fused_kernel` 46.7 ms/step (5.1%), 192 calls.
- 2048²: 184.9 ms/step (3.6%).
- The quantizer was not rewritten in 1.1: Q03/Q04/Q06/Q07/Q09 are NOT_RUN because
  the Amdahl ceiling and complexity did not justify them in this window.

## Epilogue

- `EpiRowwiseNoBias` specialization tested in the 256-row variant; no gain because
  the 256-row tile itself was negative.
- Bias is absent on the four Qwen-Image 2.1 projection shapes; the handler falls
  back if a bias is present.
- The integer reference checks `float(int64) * sa * sb` exactly; the full tensor is
  bitwise equal to comfy-kitchen on every tested shape.

## 2048²

Fused QKV was negative in 1.0 and remains within noise/+1.9…3.8% in 1.1 for the
combined candidate under clock drift. Not used for a 2048² performance claim.
