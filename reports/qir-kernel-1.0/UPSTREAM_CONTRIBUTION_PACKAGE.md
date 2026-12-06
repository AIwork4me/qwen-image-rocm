# QIR-KERNEL-1.0 — Upstream Contribution Package (draft, not submitted)

Only the personal repository was authorized for this campaign; no third-party
PR was opened automatically. Each item below is ready for review by the owning
project.

## U1 — Fused single-stream QKV for Qwen-Image 2.1

- **Project:** ComfyUI / comfy-kitchen (Apache-2.0 / GPL-3.0 boundary respected).
- **Problem:** Qwen-Image 2.1 performs `to_q`, `to_k`, `to_v` with the same
  input; INT8 ConvRot rotates+quantizes that input three times and launches
  three GEMMs per block.
- **Minimal reproducer:** `bench/qir_kernel/microbench.py` + fixed-conditioning
  `trace_run` pair; 32 blocks, M=4096.
- **Root cause:** three independent `int8_linear` calls with identical
  activation; ConvRot input transform is duplicated.
- **Patch:** `integrations/comfyui/qir_fusion/__init__.py` — env-gated custom
  node, no ComfyUI source modification; concat int8 qdata/scales and call one
  `int8_linear`.
- **Correctness:** fixed conditioning, 8/8 steps bitwise for INT8 and BF16,
  pixels identical; `tests/qir_kernel/test_mutations.py` verifies the
  evaluator catches QKV permutation and scale errors.
- **Physical benchmark:** QKV GEMM 174.9→158.4 ms/step (9.4%), rotation/quant
  62.8→52.5 ms, DiT 7.400→7.292 s (+1.46%, paired CI [−0.112,−0.055]).
- **Failure cases:** mixed quant layouts/convrot groups raise fail-closed;
  duplicate-weight mode must not be used on 24 GB; 2048² shows no DiT gain.
- **Scope/limitations:** gfx1100 measured; source-portable but INT8 bitwise
  property must be revalidated on a different hipBLASLt/comfy-kitchen build.
- **License:** integration code MIT; ComfyUI stays GPL-3.0 via custom_nodes.

## U2 — Cross-process text-encoder nondeterminism (quality infrastructure)

- **Project:** ComfyUI / PyTorch ROCm / AOTriton.
- **Problem:** same prompt/seed on two fresh ComfyUI servers produces
  LPIPS 0.003–0.051, SSIM 0.946–0.997; context tensors differ (max|Δ|=0.25)
  while the DiT is bitwise reproducible under fixed conditioning.
- **Minimal reproducer:** run the same `REF-TURBO-INT8-8` twice; compare
  `p3-poster-text-42-r0.png`; no optimization involved.
- **Root cause:** Qwen3-VL TE uses AOTriton/flash SDPA whose reduction is not
  deterministic across processes for this shape (DiT CK/flash path is stable
  under fixed context).
- **Suggested fix:** deterministic TE option (math SDPA or deterministic
  reduction) or expose cached conditioning for A/B; document that image-based
  quality gates need a noise floor.
- **Impact:** without this, historical “INT8 near-lossless” claims are
  confounded by baseline noise; see K05 report.

## U3 — BF16 square-GEMM heuristic gap on ROCm 7.2.4

- **Project:** hipBLASLt / rocBLAS / PyTorch ROCm.
- **Observation:** measured BF16 4096³ = 52.3 TFLOPS vs 60.3 TFLOPS at
  N=24576 and 60.3 at K=12288; the same current stack makes BF16-40 63.85 s vs
  the historical 55.21 s. INT8 is unaffected (~85 TOPS).
- **Reproducer:** `bench/qir_kernel/microbench.py --resolution 1024`,
  `kernels/rdna3/hipblaslt_sweep.cpp`, `rocblas_sweep.cpp`.
- **Caveat:** the sweep tool's layout validation currently fails; the
  contribution is the observation + a request for an upstream heuristic review,
  not an algorithm patch.
- **Ask:** add a validated shape-keyed algorithm cache / heuristic check for
  4096³ on gfx1100; do not hard-code W7900 solution IDs.

## U4 — Prefix KV split-attention (future)

- **Project:** comfy-kitchen.
- **Observation:** 9 ms/step `torch.cat` of 52-token prefix with 4096-token
  current K/V per block (~1% of step).
- **Idea:** attention kernel that consumes prefix and current K/V as two
  segments, avoiding the concat; must preserve values bitwise.
- **Status:** NOT_RUN (below 2% gate alone; combine with QKV/RoPE epilogue).

## Draft PR description (personal repo)

Title: **QIR-KERNEL-1.0: RDNA3 DiT Kernel Acceleration, Numerically Safe
Operator Fusion & Linux Radeon Portability**

Body highlights: real W7900 environment; INT8 path RCA; single-stream fused QKV
Tier S with +1.46% DiT; CK rejected Tier R; 2048² negative; TE nondeterminism
finding; 24 GB XTX plan without physical claim; all gates, scoreboards, raw
records and negative results linked.
