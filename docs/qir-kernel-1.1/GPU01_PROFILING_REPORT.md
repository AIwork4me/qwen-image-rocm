# GPU01 — Full-resolution Profiling & Shape Inventory

## 1024² cached step (torch profiler; profiler adds ~100% overhead, used only for attribution)

| Op | ms/step | share | calls |
|---|---:|---:|---:|
| INT8 WMMA GEMM (all) | 673.40 | 73.0% | 192 |
| gate_up 4096×24576×4096 | 310.5 | | 32 |
| QKV 4096×4096×4096 | 174.9 | | 96 |
| down 4096×4096×12288 | 129.8 | | 32 |
| attn out 4096×4096×4096 | 58.1 | | 32 |
| CK int8 attention | 116.8 | 12.7% | 31 |
| block0 flash | 13.9 | 1.5% | 1 |
| ConvRot quant | 46.7 | 5.1% | 192 |
| AdaLN | 18.0 | 2.0% | 65 |
| RMS+RoPE | 9.4 | 1.0% | 32 |
| cat | 9.2 | 1.0% | 74 |
| launches | 29.3 | — | 883 |

XOR GEMM reduces the 192 GEMM calls to **642.4 ms (−4.6%)**; everything else is
unchanged. MLP gate_up+down = 440.6 ms (47.6% of the step) historically; with XOR
it is 419 ms.

## 2048² cached step

| Category | ms | share |
|---|---:|---:|
| INT8 GEMM (192) | 2641.5 | 51.1% |
| CK int8 attention (31) | 1782.3 | 34.5% |
| block0 flash | 222.6 | 4.3% |
| ConvRot quant | 184.9 | 3.6% |
| AdaLN | 87.6 | 1.7% |
| RMS+RoPE | 36.7 | 0.7% |

Attention is 38.8% at 2048² vs 14.1% at 1024². **Do not reuse the 1024 proportions.**

## Roofline / ceilings

- INT8 pure MMA: 100.1 TOPS (clock 2174–2179 MHz under load).
- INT8 + LDS fragment reads: 94.2 TOPS.
- BF16 pure MMA: 100.08 TFLOPS (same 16×16×16 WMMA cadence).
- Baseline 86 TOPS = 86% pure / 91% LDS. XOR 90.3 = 90% pure / 96% LDS.
- 2048² int8 attention ≈ 38 TFLOPS; block0 flash ≈ 20 TFLOPS.
- Amdahl: perfect GEMM → 1024² step −~14% (GEMM share 73% at +10% max); to reach
  the 6.40 s DiT target attention/quantization/VAE must also improve.

## Memory lifetime

1024² DiT 13.59 GB peak. 2048² DiT phase 9.77 GB, VAE phase 26.5 GB (timeline at
0.2 s). Full map in `MEMORY_LIFETIME_MAP.json`.
