# K03 — RDNA3 GEMM Kernel Research

## 1. Measured ceilings (real gfx1100, torch/hipBLASLt/comfy-kitchen)

| Operation | Shape | Measured | Notes |
|---|---|---:|---|
| copy bandwidth | 1 GiB bf16 | 701.8 GB/s | 81% of 864 GB/s nominal |
| BF16 linear | 4096×4096×4096 | 52.3 TFLOPS | model qkv/out path |
| BF16 linear | 4096×24576×4096 | 60.3 TFLOPS | gate_up |
| BF16 linear | 4096×4096×12288 | 60.3 TFLOPS | down |
| INT8 `torch._int_mm` | 4096³ | 85.8 TOPS | raw int8 GEMM + separate dequant needed |
| INT8 comfy-kitchen | QKV/out/gate_up/down | 84.9–86.0 TOPS | fused rotate+quant+scale epilogue |
| INT8 attention | 4096×4148×128×32 | 74 TFLOPS | CK int8 |

`torch._int_mm` and comfy-kitchen agree within noise on the GEMM itself; the
comfy-kitchen path additionally fuses activation rotation/quantization and the
rowwise-scale/BF16 epilogue, so switching to `_int_mm` would be slower
(we measured +0.35–2.1 ms of dequant epilogue per call). **No headroom was
found by replacing the INT8 GEMM library.**

## 2. hipBLASLt / rocBLAS algorithm sweep

Tools delivered:
- `kernels/rdna3/hipblaslt_sweep.cpp` (hipBLASLt ext API, enumerate heuristics)
- `kernels/rdna3/rocblas_sweep.cpp` (rocBLAS solution indices)

The tools compile for gfx1100 and enumerate/benchmark solutions, but their
layout validation check fails (small 8×5×7 control: max |error| = 3.38 vs the
CPU reference; the two libraries agree with each other, so the fault is in the
tool's row-major↔column-major descriptor mapping, not the libraries). Because a
layout-invalid sweep can benchmark a different problem, **all TFLOPS numbers
from the sweep are rejected as INCONCLUSIVE** and are not used in any claim or
optimization. The sweep is retained as a reproducible tool plus failure RCA;
fixing the descriptor derivation is a documented next step, not a success.

## 3. RDNA3 WMMA / custom kernel

The hot INT8 kernel already is a gfx1100 WMMA kernel
(`gemm_wmma_kernel<MmaInt8, EpiRowwise, bf16, 128,128,128, ...>`) from
comfy-kitchen. A custom Triton GEMM (`kernels/rdna3/triton_gemm.py`) was written
for correctness-checked BF16 and INT8 comparison; results are recorded in
`gemm_kernel_scoreboard.json`/the K03 log. A rocWMMA HIP kernel was not
completed in this window (NOT_RUN); the measured library ceiling and the
validated Triton result define the achievable envelope.

## 4. INT8 dequantization + GEMM fusion

The source RCA (`INT8_CONVROT_SOURCE_RCA.md`) shows there is no BF16 weight
materialization and no repeated weight dequantization to remove. The real
duplicated work is the QKV input rotation+quantization, removed by K02's fused
QKV (bitwise identical). D0/D1/D2/D3 as defined in the mission therefore map to:
- D0 frozen reference: measured;
- D1 dequant kernel optimization: **N/A — no dequant kernel in the GEMM path**;
- D2 dequant+GEMM fusion: **N/A** (already fused quant+GEMM+scale);
- D3 shared activation transformation: **implemented as fused QKV** (Tier S);
- D4 hardware-native low precision (W4A8): not used (different weights/precision
  contract; historical typography risk).

## 5. Epilogue fusion

- GEMM + bias + rowwise scale + BF16 output: already fused in comfy-kitchen.
- GEMM + SiLU-gate + down projection: already fused via
  `linear_input_act(..., "swiglu")`.
- GEMM + residual: fused variants exist (`int8_linear_modulated`,
  `int8_linear_rms_modulated`) and are used by the checkpoint path where
  applicable.
No new epilogue fusion with a validated ≥2% gain was found.

## 6. Portability

- INT8 ConvRot kernels are gfx1100/gfx11-family code compiled by comfy-kitchen;
  RX 7900 XTX (same gfx1100) can reuse the binary, but must retune/validate
  workspaces and clocks.
- BF16 hipBLASLt paths are portable but their square-GEMM algorithm is the
  observed weak point on this stack (52 vs 60 TFLOPS); a validated algorithm
  cache keyed by GPU/ROCm/hipBLASLt/shape is the right upstream contribution,
  not a hard-coded W7900 solution index.
- The custom QKV fusion is source-portable across gfx1100; no W7900-specific
  algorithm ID is used.

## 7. Verdict

K03 is **PARTIAL/NEGATIVE**: the GEMM inventory and roofline are complete; the
INT8 GEMM is already at the measured library ceiling; the algorithm sweep is
inconclusive due to a layout bug; the custom Triton result is the only completed
custom-kernel data point. No K03 optimization is admitted to production.
