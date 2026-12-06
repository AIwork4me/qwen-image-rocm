# K01 — Real GPU Profiling & Bottleneck Discovery

**Hardware:** physical gfx1100 48 GB (W7900 class), UUID `GPU-20ce0bf9cd50a8c2`
**Stack:** ROCm HIP 7.2.53211, torch 2.10.0+rocm7.2.4, ComfyUI 0.43.0 (`b5a4321`), comfy-kitchen 0.2.40
**Method:** PyTorch profiler around exactly one cached DiT call (step 2 of a
Turbo 8-step request), `record_shapes=True`, CPU+CUDA activities, chrome trace
export. The profiled call measures 1.86 s vs 0.927 s unprofiled (+100%
profiler overhead); **profiler timings are used only for kernel attribution,
never for end-to-end performance.** GPU-busy is the sum of kernel/memcpy event
durations over the first-to-last kernel span inside that call.

## 1. Where the time goes (INT8 Turbo 8-step, 1024², cached step)

| Category | ms/step | % of step | Evidence |
|---|---:|---:|---|
| INT8 GEMM (`gemm_wmma_kernel<MmaInt8>`) | 673.58 | 72.9% | 192 calls |
| Attention (31× CK int8 + 1× AOTriton flash) | 130.63 | 14.1% | `int8_attn_kernel` 116.74 + `attn_fwd` 13.89 |
| Activation rotate+quantize (`convrot_quant_fused`) | 62.75 | 6.8% | 285 calls |
| Elementwise + cat copies | 20.18 | 2.2% | 244 calls |
| Fused AdaLN | 18.06 | 2.0% | 65 calls |
| Fused RMSNorm+RoPE | 9.39 | 1.0% | 32 calls |
| Other | 1.21 | 0.1% | — |
| **GPU busy** | **915.8** | **98.9% of 925.7 ms wall** | 892 kernels |

The pipeline is **GPU-bound**: host dispatch and Python are not the bottleneck
in steady state. `torch.compile`/HIP graphs cannot recover more than the ~1%
non-busy gap (recorded as a rejected hypothesis).

## 2. Where the time goes (BF16 40-step, 1024², cached step)

| Category | ms/step | % | Evidence |
|---|---:|---:|---|
| BF16 GEMM (`Cijk_Alik_Bljk_BBS_BH`) | 1046.55 | 66.9% | 200 calls |
| Attention (`attn_fwd`, AOTriton flash) | 439.44 | 28.1% | 32 calls |
| Elementwise + cat | 42.35 | 2.7% | 277 |
| AdaLN | 18.44 | 1.2% | 65 |
| RMSNorm+RoPE | 9.56 | 0.6% | 32 |
| **GPU busy** | **1556.4** | **99.5% of 1563.5 ms** | 609 kernels |

BF16 GEMM breakdown from `key_averages(group_by_input_shape=True)`:
QKV+out `[4096,4096]×[4096,4096]` 336.0 ms / 128 calls (52.3 TFLOPS);
gate_up `[4096,4096]×[4096,24576]` 436.6 ms (60.3 TFLOPS);
down `[4096,12288]×[12288,4096]` 273.1 ms (60.3 TFLOPS).
The **square 4096³ GEMM is the BF16 gap** vs the 60 TFLOPS large-N shapes.
This round's stack reproduces the historical 55.2 s BF16-40 only at 63.7 s;
the regression is in the square BF16 GEMM path, not attention (439 vs ~430 ms
historical). It is recorded as environment drift, not as a QIR optimization.

## 3. GEMM shape inventory (real dispatch, 1024² cached step)

| Op | M | N | K | dtype | calls/step | ms/step | TFLOPS/TOPS |
|---|---:|---:|---:|---|---:|---:|---:|
| QKV ×3 (baseline) | 4096 | 4096 | 4096 | INT8 ConvRot | 3 | 174.9 | 85.8 TOPS |
| QKV fused (QIR) | 4096 | 12288 | 4096 | INT8 ConvRot | 1 | 158.4 | 85.5 TOPS |
| attention out | 4096 | 4096 | 4096 | INT8 ConvRot | 1 | 58.1 | 85.8 TOPS |
| MLP gate_up | 4096 | 24576 | 4096 | INT8 ConvRot | 1 | 310.8 | 86.0 TOPS |
| MLP down (fused SiLU gate) | 4096 | 4096 | 12288 | INT8 ConvRot | 1 | 129.8 | 84.9 TOPS |
| BF16 QKV+out | 4096 | 4096 | 4096 | BF16 | 4 | 336.0 | 52.3 TFLOPS |
| BF16 gate_up | 4096 | 24576 | 4096 | BF16 | 1 | 436.6 | 60.3 TFLOPS |
| BF16 down | 4096 | 12288 | 4096 | BF16 | 1 | 273.1 | 60.3 TFLOPS |

At 2048² the target sequence is 16384 tokens; the same shapes scale M
4096→16384 (attention is O(S²)). Full inventory CSV:
`bench/results/qir-kernel-1.0/GEMM_SHAPE_INVENTORY.csv`.

## 4. Attention dispatch matrix (measured, not assumed)

The INT8 checkpoint **embeds** `comfy_attention.config` in blocks 1–31,
selecting `comfy_kitchen_int8`; block 0 has no config and uses the global
`attention_pytorch` (AOTriton flash). Therefore the default INT8 run already
executes CK int8 attention for 31/32 blocks. `--use-ck-attention` only changes
block 0 and buys ≈1.1% DiT (7.40→7.32 s) while changing numerics
(fixed-conditioning final latent max |Δ|=1.09, cosine 0.9967) → **Tier R**,
not admitted. This explains the historical LF2=LF3 observation.

## 5. INT8 ConvRot RCA

See `docs/qir-kernel-1.0/INT8_CONVROT_SOURCE_RCA.md`. Summary: the path is a
true INT8 WMMA GEMM with dynamic INT8 activation rotation+quantization and a
fused rowwise-scale/BF16 epilogue. No BF16 weight materialization exists;
"dequantization fusion" as hypothesized in the mission is **falsified** for
this stack. The duplicated work is the QKV input rotation/quantization (3×),
which fused QKV removes (bitwise-identical results).

## 6. Roofline and Amdahl ceilings (measured)

- Copy bandwidth: **701.8 GB/s** (81% of the 864 GB/s vendor figure).
- BF16 GEMM: 52.3 (square) – 60.3 TFLOPS (large N).
- INT8 GEMM: ~85 TOPS (comfy-kitchen and `torch._int_mm` agree; no headroom
  from switching to `_int_mm`).
- INT8 attention image segment: 74 TFLOPS; BF16 flash: 20.2 TFLOPS.
- Cached INT8 step: 925.7 ms; GEMM 72.9%. Halving GEMM → 1.57× step; removing
  all attention → 1.16×; removing all quant rotation → 1.07%.
- End-to-end at 1024²: DiT 7.40 s of 8.54 s (86.7%), VAE 0.91 s (10.7%),
  fixed overhead ~0.23 s. Even an infinitely fast DiT caps the client E2E at
  7.5×; realistic kernel work is diluted by VAE.

## 7. Bottleneck conclusion

For the frozen INT8 Turbo 8-step contract the remaining credible levers are
(a) the duplicated QKV input transformation and GEMM launches (implemented,
+1.3–1.5%), (b) the 4096³ BF16 GEMM algorithm for BF16 profiles (not yet
beaten by a validated public-library sweep), and (c) marginal attention/cat
work that does not survive the 2% admission + Tier-N gate. The 73% INT8 GEMM
share is already at the measured library ceiling; a materially faster step
requires a new INT8 GEMM kernel, not more operator fusion.
