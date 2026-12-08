# QIR-KERNEL-2.0 Q01 — HIP Event / Operator Profiling Report

## 1. Measurement identity

* GPU: gfx1100 48GiB W7900-class, PCI 0000:23:00.0.
* Events: `torch.cuda.Event(enable_timing=True)` (HIP events under ROCm).
* Trace: PyTorch profiler (`ProfilerActivity.CPU+CUDA`, record_shapes,
  profile_memory) on DiT call index 2 (a cached 1024²/24-step forward).
* Kernel names below are the real ROCm device symbols reported by the
  profiler; grid/block/VGPR/SGPR/LDS/occupancy are **UNAVAILABLE** in this
  trace and are left null (no estimates).

## 2. Profiler overhead (self-qualification)

| arm | whole 24-step generation | one profiled step |
|---|---:|---:|
| no instrumentation | 40.25 s (ksampler 40.25) | 1.559 s |
| one-step torch profiler | 41.03 s | ~3.12 s kernel sum |
| trace save (`QIR_TRACE_DIR`) | 40.46 s | ~1.56 s |
| activation capture (256 rows) | 40.36 s | ~1.56 s |

Operator-level torch profiling roughly doubles the profiled step and adds
~1.9% to the whole 24-step generation; it is used **only for attribution**, not
for performance claims. Step-level ComfyUI timing is the product's own event
timing and is used for the scoreboard. Block-level and ROCprofiler arms were
not run; no low-overhead block/operator claim is made.

## 3. 1024² cached step attribution (GPU kernel self time)

Total GPU kernel time: **1559.2 ms** (baseline) / **1297.7 ms** (exact).
This matches the run-record step time (1.559 s), so the kernel sum is not
double-counted: `aten::` and `comfy_kitchen::` wrapper rows are excluded from
the totals; only device kernels are summed.

| category | baseline ms | share | exact ms | share | delta |
|---|---:|---:|---:|---:|---:|
| GEMM | 1049.30 | 67.30% | 788.48 | 60.76% | −24.9% |
| Attention (AOTriton flash `attn_fwd`) | 439.63 | 28.20% | 440.43 | 33.94% | +0.2% |
| Elementwise (SiLU/mul/add) | 32.59 | 2.09% | 31.84 | 2.45% | −2.3% |
| Modulation (AdaLN) | 18.40 | 1.18% | 18.00 | 1.39% | −2.2% |
| Norm+RoPE | 9.64 | 0.62% | 9.46 | 0.73% | −1.9% |
| Copy/cat | 9.57 | 0.61% | 9.39 | 0.72% | −1.9% |
| Other | 0.05 | 0.00% | 0.05 | 0.00% | |

GEMM role breakdown (from `aten::mm` input shapes; real model):

| role | count | baseline ms | exact ms | delta |
|---|---:|---:|---:|---:|
| MLP gate/up `[4096,4096]×[4096,24576]` | 32 | 437.40 | 362.15 | −17.2% |
| QKV + attention-out `[4096,4096]×[4096,4096]` | 133 | 335.10 | 238.31 | −28.9% |
| MLP down `[4096,12288]×[12288,4096]` | 32 | 276.40 | 187.63 | −32.1% |
| **GEMM total** | 197 | 1049.3 | 788.5 | **−24.9%** |

Real kernel names observed include:
`Cijk_Alik_Bljk_BBS_BH_MT128x128x16_MI16x16x16x1...` (rocBLAS/Tensile BF16),
`attn_fwd` (AOTriton flash), `comfy::hip_backend::adaln_kernel`,
`comfy::hip_backend::rms_rope_wave32_128_kernel`,
`CatArrayBatchedCopy`, `elementwise_kernel_manual_unroll`.

## 3b. 2752x1536 (16512 target tokens) attribution

Profiled cached step (torch profiler; kernel times inflated ~19% by tracing,
relative shares are the evidence):

| category | ms | share |
|---|---:|---:|
| Attention (`attn_fwd`, 32 calls) | 9037.5 | 66.52% |
| GEMM (all) | 3905.7 | 28.75% |
| hipMemGetInfo / other | 347.1 | 2.55% |
| Elementwise (SiLU/mul) | 132.7 | 0.98% |
| AdaLN | 90.6 | 0.67% |
| Norm+RoPE | 37.4 | 0.28% |
| Copy/cat | 35.8 | 0.26% |

GEMM roles at 2752:

| role | count | ms |
|---|---:|---:|
| MLP gate/up `[16512,4096]×[4096,24576]` | 32 | 1735.7 |
| QKV + out `[16512,4096]×[4096,4096]` | 128 | 1195.0 |
| MLP down `[16512,12288]×[12288,4096]` | 32 | 973.5 |

This is why the EXACT GEMM table alone is only ~6% end-to-end at 2752: GEMM
is 28.75% of the step, so a −25% GEMM improves the step by only ~7%. Attention
is the remaining bottleneck; the K/V layout candidate did not transfer.

**Layout note:** the standalone attention microbench shows a 30% K/V layout
cliff at 16512 (bitwise output), but the in-model end-to-end increment was not
established: the fresh 2752 A/B exact-GEMM-only arm (254.672 s) matches the
earlier layout "combo" (254.624 s) within clock drift. Verdict
`NO_ESTABLISHED_GAIN_IN_MODEL`; the 30% microbench number must not be quoted as
an end-to-end gain.

## 4. Answers to the Q01 questions

1. **Largest real remaining bottleneck**: at 1024² it is GEMM before the fix
   (67.3%) and Attention after the fix (33.9% of a smaller step). At
   12288/16512 tokens attention dominates and dilutes the GEMM gain to
   5.8–6.1%.
2. **BF16 GEMM algorithm degradation**: confirmed and fixed. The stock
   heuristic is ~10–29% slower than the selected bitwise solution depending on
   shape.
3. **Shape/layout cliff**: no F0 path available; the current SDPA path is
   measured separately (Q05). The GEMM shape table has no missing shape in the
   frozen workload.
4. **MLP intermediate traffic**: real, but the unfused boundary is only
   ~0.9–2% (SwiGLU mul 14.3 ms, SiLU 10.1 ms of 1559 ms). `NO_GO_LOW_ROI`.
5. **Eliminable GPU waits**: no evidence of a large wait; profiler traces show
   dense kernel dispatch. HIP Graph/torch.compile not admitted (historical GPU
   busy 98.9%, Amdahl <1%).
6. **Multi-reference duplicate copies**: editing path not physically available;
   `INTEGRATION_NOT_PHYSICALLY_VERIFIED`.

## 5. ROI ranking (physical evidence)

| rank | candidate | measured headroom | verdict |
|---:|---|---:|---|
| 1 | Bitwise rocBLAS solution table | GEMM −24.9%, DiT −16.1% at 1024²/24 | DONE / EXACT |
| 2 | F0 attention autotune | blocked (dependency/source) | BLOCKED |
| 3 | Layout/zero-copy attention | measured in Q05 | see LAYOUT scoreboard |
| 4 | MLP epilogue fusion | <1% step | NO_GO |
| 5 | KV cache re-engineering | <1% step | NO_GO |
| 6 | HIP Graph/compile | <1% Amdahl ceiling | NOT ADMITTED |

## 6. Evidence files

* `delivery/qir-kernel-2.0/evidence/OPERATOR_LATENCY.csv` (713 rows, both arms)
* `delivery/qir-kernel-2.0/evidence/OPERATOR_LATENCY_BASE.csv`
* `delivery/qir-kernel-2.0/evidence/OPERATOR_LATENCY_EXACT.csv`
* raw profiler `key_averages.json` / `trace.json.gz` in `/opt/work/qir20/profiles`
  (registered in the artifact manifest; not all raw traces are in Git).
