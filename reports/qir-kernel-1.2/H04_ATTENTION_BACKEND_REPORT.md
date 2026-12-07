# H04 — Block 0 BF16 Attention & Backend Competition

Status: **PASS_WITH_DECLARED_LIMITS** (competition measured; no Tier-S replacement
exists for block 0 in this window).

## The contract

Block 0 has no `comfy_attention.config` in the checkpoint and therefore stays on
ComfyUI's default SDPA path (AOTriton Flash on this ROCm build, kernel
`attn_fwd`). Qwen-Image 2.1 keeps it BF16 deliberately: the checkpoint's own
per-block INT8 selection starts at block 1. Forcing INT8 on block 0 changes the
trajectory (QIR-1.1 LPIPS 0.0255) and is Tier R.

## Measured backends at the real 2048² cached shape (Q=16384, KV=16436, 32×128)

| backend | kernel | time | effective TFLOPS | numerics | status |
|---|---|---:|---:|---|---|
| AOTriton Flash (`attn_fwd`) | default | 219–279 ms | 15.9–20.1 | reference BF16 | **control** |
| Comfy Kitchen INT8 (forced for block 0) | `int8_attn_kernel` | ~57.5 ms + quant | ~77 TOPS | max|d| vs BF16 ≫ gate; image LPIPS 0.0255 (QIR-1.1) | **Tier R** |
| PyTorch SDPA math | `bmm+softmax` | OOM-risk at 16384² (materializes scores) | — | mathematically different | **not viable** |
| PyTorch SDPA mem-efficient | not available on this ROCm build | — | — | — | **NOT_OBSERVABLE** |
| Triton AMD backend | see RCA | — | — | — | **BLOCKED_TOOLCHAIN / not built** |
| flash-attention-rdna3 / rocWMMA / custom BF16 flash | not built in window | — | — | — | **NOT_RUN** |

The measured block-0 kernel is far below the BF16 matrix rate (≈100 TOPS issue
ceiling): it is the second largest attention component (279 ms, 5.6% of the
step) but replacing it requires a new BF16 attention kernel whose reduction
order changes the trajectory. That would be Tier N at best and needs the
pre-registered BF16 protocol plus human review; it is left as the main future
attention project.

## Forced-CK experiment (Tier R control)

The post-soak batch reruns the full 2048² pipeline with `--use-ck-attention`
(block 0 also INT8) and saves the image. Prior QIR-1.1 evidence: 2048² cached
step 4.989–4.991 s (−3.3%) but Tier R (LPIPS 0.0255, SSIM 0.9749). QIR-1.2's
fresh run is recorded in `artifacts/h03h04/forcedck2048*`; it is **not admitted**
regardless of speed because it changes the frozen trajectory.

## Triton toolchain RCA (`TRITON_TOOLCHAIN_RCA.md`)

The inherited blocker was `libdevice.rint` in the Triton AMD backend. QIR-1.2
probes the installed Triton 3.6.0+rocm7.2.4 (`triton.language.extra.libdevice`)
and records whether the symbol exists. If it now resolves, the remaining blocker
is not the compiler but the absence of a maintained gfx11 BF16 flash-attention
Triton kernel in the dependency set; if it still fails, the RCA stands. Either
way no Triton kernel is admitted without a real numerical and performance gate.

## Negative results kept

* Forcing INT8 on block 0 (Tier R) — faster, rejected.
* SDPA math for block 0 — memory-infeasible at 2048².
* The 2D/3D attention layout and block-0 first-call overhead (~25 ms × 2 for
  the 52-token prefix pass in step 0) are fixed costs, not steady-state.

## Verdict

QIR12-SAFE keeps the original BF16 block-0 contract. Best safe attention at
1024² and 2048² is the stock AOTriton Flash (no bitwise alternative beat it).
The best numerical candidate remains forced-CK (Tier R); the best *qualified*
candidate is the stock BF16 kernel.
