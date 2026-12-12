# QIR-A7-FA2 Experiment Protocol (pre-registered, frozen before formal competition)

Branch: `mission/qir-a7-fa2-real-competition` (forked from 227fe3b, QIR-A7-F0 final).
Venv: `~/qir/bf16/venv` (torch 2.14.0+rocm10.2.0, triton 3.9.0+git0a6e13e6, hip 7.17.26434, amd-torch-device-gfx1100).
GPU: RX 7900 XTX gfx1100, 24536 MiB. Supervised domain: research-4g/8g via memory_supervisor (vramwait 23000MiB → preflight → begin → gpu_worker → complete), per SAFETY_POLICY v2 + E0037 sync discipline (sync after every warmup call; no unsynced chained launches).

## Frozen competitors (A7 side — MUST NOT change during competition)
- A7 STRICT = cell T4 (use_exp2=F, mask_elim=F, stages=3), artifact `triton_fa_factorial.py` sha256 08cbae70…496d09
- A7 PERF = cell T7 (use_exp2=T, mask_elim=T, stages=3), same artifact
- Config source `a7_config.json` sha256 6e6e8784…404804; tiles BLOCK_M=128 BLOCK_N=64 num_warps=8
- Harness `qaf_common.py` sha256 154e952c…ff04b (bench: 10 warmup w/ per-call sync, 30 timed iters, CUDA-event + wall)

## Frozen workloads (D2; identical to QIR-A7-F0 QAF06/08)
| WP | res | B | H | D | Q | KV |
|---|---|---|---|---|---|---|
| BDU1024 | 1024×1024 | 1 | 32 | 128 | 4096 | 4340 |
| UPL1920 | 1920×1088 | 1 | 32 | 128 | 8160 | 9001 |
| BDAportrait | 1536×2048 | 1 | 32 | 128 | 12288 | 12537 |
| RLG2752 | 2752×1536 | 1 | 32 | 128 | 16512 | 18428 |

Materialization: seed 20261212, torch CPU Generator, product layout (1,N,H*D) bf16, non-causal, no dropout, softmax scale = 1/sqrt(D) = 0.08838834764831845 (must equal every backend's default; verified per backend). Padding to equal length allowed only if mathematically equivalent (padded tokens masked to −inf logits ⇒ zero softmax weight) and padding+layout+crop costs included in operator latency.

## Backend bring-up budget (per candidate)
≤3 fix rounds each with root-cause hypothesis; ≤90 min build+diagnose; no unbounded version sweeps; no blind GPU retries. GPU smoke under supervisor only, serial.

## Fairness
- Track P: each qualified public backend at its official default/production config.
- Track T: official autotune first (e.g. FLASH_ATTENTION_TRITON_AMD_AUTOTUNE), then pre-registered bounded search (≤32 configs, ≤20 min GPU per backend·workpoint, recorded).
- Timing: GPU-event elapsed (primary) + synchronized host wall-clock; same protocol for all.
- A7 numbers = frozen configs above (no re-tuning this mission).

## Statistics
5 independent process-level units per backend·workpoint (balanced interleaving ABBA/BAAB), ≥10 warmup, ≥30 valid iters; report median/mean/P90/P95/std/CV; paired bootstrap CI95% (10k resamples) on process medians; process = independent unit. Extend to ≥10 units if CI95% of ratio spans any pre-registered threshold below.

## Pre-registered practical-difference bands (frozen before measurement)
- A7 ≥5% faster, CI clears 5% → PRACTICAL_LEAD; ≥10% → STRONG_LEAD
- equivalence CI fully inside ±5% → PRACTICALLY_EQUIVALENT
- A7 ≥5% slower, CI clears 5% → PRACTICALLY_BEHIND
- else INCONCLUSIVE

## Numerics gate (v2.1, inherited + renamed)
Primary gate vs independent fp32 chunked reference: rel_l2, RMSE, max_abs, cosine, NaN/Inf=0; `beyond_1ulp_rms_floor_ratio` (historical "1-ULP" metric — NOT a true ULP distance; name corrected per FAC18, thresholds unchanged: A7 must stay ≤ 2× its QIR-A7-F0 frozen ratio 4.4e-3-class bound; public backends judged by same gate). Secondary: pairwise bitwise ratio vs named baselines, standard bf16 ULP histogram vs fp32 ref (true ULP distance, new FAC18 requirement), signed-zero, determinism (2 reruns bitwise-identical), tails/padding/extremes/zero-input/large-logits/non-contiguous.

## Holdout
D2 holdout corpus = seed 20261213 (same shapes), used only for post-hoc requalification after any evaluator fix; never for tuning.
