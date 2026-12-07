# GPU08 — Operator Fusion, Runtime & Exploratory Acceleration

## 1. Fusion audit (existing vs new)

| Fusion | Source | Status | Evidence |
|---|---|---|---|
| SwiGLU gate/up single GEMM | ComfyUI 0.43 qwen_image21 | ALREADY_OPTIMIZED | 32 gate_up calls/step |
| SiLU folded into down-input quantizer | ComfyUI/comfy-kitchen | ALREADY_OPTIMIZED | down 123 ms after XOR |
| Fused RMSNorm+RoPE | comfy-kitchen | ALREADY_OPTIMIZED | 9.4 ms/step |
| AdaLN / gated residual | comfy-kitchen | ALREADY_OPTIMIZED | 18.0 ms/step |
| Exact prefix KV cache | ComfyUI 0.43 | ALREADY_OPTIMIZED | prefix pass counted once |
| Fused QKV (new in 1.0) | QIR | VERIFIED, Tier S | A1 1.44% |
| XOR GEMM (new in 1.1) | QIR | ADMITTED, Tier S | A2 4.73% |

Not reimplemented: no duplicate AdaLN/RoPE/SwiGLU kernel was written; they are
already present.

## 2. Fusion candidates NOT_RUN (Amdahl/risk)

- AdaLN + activation quantization, GEMM epilogue + residual, QK norm+RoPE+quant,
  attention output layout, MLP intermediate streaming, scheduler update fusion,
  GPU-side denoising loop.
- Reason: each is <2% of the 1024² step (AdaLN 2.0%, quant 5.1% but already fused),
  or requires a new kernel with Tier-S proof; none was pre-registered as a
  standalone performance candidate.

## 3. Runtime (HIP Graph / torch.compile) — bounded rejection

1.0 measured GPU busy 98.9% on the cached 1024² step. This mission's profiler
shows the same structure: 73% GEMM + 14% attention + 5% quant, with 883 launches
but only 29 ms of launch/overhead. Eliminating host gaps cannot reach 2% if the
GPU is already busy; stale-input/shape hazards add risk. **No Graph/compile claim.**
GRAPH_REPLAY_QUALIFICATION.json records the decision and the required test matrix
(stale input/cond/latent/seed/prompt/resolution/shape/lifetime) as NOT_RUN.

## 4. Exploratory (QIR-EXPLORATORY, separate namespace)

| ID | Technique | Status | Reason |
|---|---|---|---|
| X01 | Block-wise mixed precision | NOT_RUN | no weights/training; changes contract |
| X02 | INT4/W4A8 | CAPABILITY_ONLY | CK has W4A8 kernels; no Qwen 2.1 INT4 checkpoint |
| X03 | INT4/W4A4 | CAPABILITY_ONLY | gfx1100 has iu4 WMMA; no weights |
| X04 | TeaCache | NOT_RUN | 8-step Turbo error risk; no compatible implementation |
| X05 | TaylorSeer | NOT_RUN | same |
| X06 | DeepCache | NOT_RUN | same |
| X07 | First Block Cache | NOT_RUN | same |
| X08 | Sparse attention | NOT_RUN | non-exact, would break QIR-Safe |
| X09 | Token merging | NOT_RUN | changes tokens/typography |
| X10 | Reduced steps | PILOT | exploratory only, changes sampling contract |

No exploratory speedup is claimed. X02/X03 are capability probes, not benchmarks:
a low-precision weight format is not a native low-precision compute claim.

## 5. Separation

- QIR-SAFE: Fused QKV + XOR GEMM (Tier S).
- QIR-NUMERIC: BF16 TunableOp (Tier R under inherited latent gate, image-level
  non-inferior, pending human).
- QIR-MEMORY: tiled VAE 2048² profile (declared cost).
- QIR-EXPLORATORY: separate, not admissible to defaults.
