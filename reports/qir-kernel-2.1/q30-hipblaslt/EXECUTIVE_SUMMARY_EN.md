# Q30 Executive Summary (EN)

**Status: `BLOCKED_DEPENDENCY` — partial evidence, GPU compute queue wedged.**
No QIR2.1 delivery or runtime default was changed.

## Direct answer

Within the evidence that can be defended, **no hipBLASLt implementation was
shown to be both faster than the QIR2.1 EXACT rocBLAS/Tensile solution and
raw-byte identical to the stock BF16 reference**. The first Q30 run reported an
"NN 1.57× faster but not bitwise" result; that result is **retracted** because
its NN descriptor used `opB=T` and computed a different contraction
(`max_abs` 34–70). Its "rocBLAS EXACT" timing arm also used
`rocblas_gemm_algo_standard`, so the solution index was ignored.

## What is solid

1. **Backend source audit (PASS).** In rocBLAS 5.2.0 / ROCm 7.2.4, negative
   solution indices are Tensile (`-(tensile_idx+1)-10`); positive indices are
   hipBLASLt (one-based). `gfx1100` is not a default-hipBLASLt architecture.
   QIR2.1 `Gemm_Rocblas_-1140856068/-1140856061` are Tensile.
2. **Retrospective TN screen.** 15 core + 3 extended shapes, up to 128
   deduplicated hipBLASLt algorithms, 3,200 candidate entries (1,391 executed), **0 raw-byte
   EXACT survivors** against the stock reference. All candidate outputs differ
   by roughly one BF16 ulp; the stock C++ call is bitwise-equal to the Python
   reference. This is real but retrospective: it did not requalify the rocBLAS
   solution-index space and is not a fresh controlled A/B.
3. **Provenance gap.** Only 6 of the 15 delivered shapes have a QIR2.0
   per-shape candidate enumeration. In 3 of those 6, the delivered ID is not the
   fastest EXACT candidate in the same ledger; a later microbench re-ranks them
   within ~3%. The QIR2.1 evidence pointer is absent from the QIR2.1 package.
4. **Epilogue (NO_OPPORTUNITY).** All 265 base-model BF16 tensors have no bias;
   the base DiT has no GEMM+Bias epilogue. The only fused post-op is ComfyUI's
   SwiGLU `linear_input_act`, not a hipBLASLt bias epilogue.
5. **CPU algebra.** Correct TN and pre-transposed NN descriptors both match an
   FP64 oracle exactly; the old NN bug computes a different product; QKV
   concat/split preserves weight bits and is bitwise-equivalent in a CPU
   reference. No GPU EXACT admission is claimed.

## What is blocked

The corrected C++ harness was built with explicit `lda/ldb/ldc`, a CPU
`--preflight`, and a GPU bitwise-comparison kernel. Its first layout self-test
used an early helper whose `ldc` was `n` (tokens) instead of `m` (output
features); for the 17×13×11 case this wrote 68 elements out of bounds and
wedged the W7900 compute queue. Copy-engine memcpy still works; kernel launches
never complete. `rocm-smi --gpureset`, `amd-smi reset -G`, clean-local-data and
process-isolation all fail; the container has no `CAP_SYS_ADMIN`/`SYS_MODULE`
and `/sys` is read-only. A host-level reset or pod reschedule is required.

Because of that, the following are **not run**:

- full rocBLAS `get_solutions` requalification on all 15 shapes;
- corrected NN layout and prepack break-even;
- corrected hipBLASLt timing (fastest non-exact candidate included);
- BF16 fused QKV numerical/performance qualification;
- workspace 0/32/128/256/512 MiB sweep on a valid candidate;
- full DiT 24/40-step A/B, trajectory, VAE and pixel gates.

## Product decision

Keep the QIR2.1 EXACT table. No customer autotune, no new layout adapter, no
fused QKV, no default backend change. The XTX 24GB target remains physically
unverified. Q30 will be re-run once the compute queue is reset; the guarded
`cross_library.cpp` and the recovery runbook are in the repository.

**PR:** https://github.com/AIwork4me/qwen-image-rocm/pull/17 (branch
`mission/qir-kernel-2.1-q30-corrected`, commit `b7d093d`).
