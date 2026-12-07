# H07 — BF16 Scientific Qualification & Remaining Kernel Research

Status: **PASS_WITH_DECLARED_LIMITS** (inherited Tier R preserved; new protocol
pre-registered; remaining experiments reconciled, not fabricated).

## H07.1 BF16 TunableOp

Inherited QIR-1.1 evidence (unchanged, not re-scored):

| metric | value |
|---|---|
| 1024² 40-step baseline | 63.663 s |
| 1024² 40-step TunableOp | 53.682 s (−15.7%) |
| first divergence | step 0 (the very first GEMM), max|Δ| 0.1328 |
| final latent | max|Δ| 2.0703, cosine 0.9984 |
| 40-step image | SSIM 0.9957, LPIPS-AlexNet 0.0024, PSNR 41.77 dB |
| verdict | **Tier R** under the inherited latent gate (max|Δ| ≤ 0.05) |

The QIR-1.2 fresh paired check (40 steps, TunableOp off vs on) is recorded in
`artifacts/h03h04/bf16_40/`. Its result is interpreted only under the new
protocol below; the inherited verdict is not changed either way.

Why it fails: TunableOp selects different rocBLAS algorithms per shape, which
changes FP32 accumulation order. The first step already exceeds the gate; the
error then propagates through 40 steps. A bitwise-compatible algorithm or a
selective replacement that keeps the inherited algorithm on the offending
shapes would be required for Tier S, or a new pre-registered non-inferiority
protocol for Tier N. Neither is admitted by the inherited contract.

## H07.2 New BF16 protocol

`campaign/qir-kernel-1.2/BF16_NONINFERIORITY_PROTOCOL.json` was pre-registered
before the QIR-1.2 BF16 run: frozen confirmation set (3 prompts × 2 seeds,
1024², 40 steps), latent max|Δ| ≤ 0.05 and cos ≥ 0.9999, image PSNR ≥ 45 dB,
SSIM ≥ 0.999, LPIPS ≤ 0.01, OCR exact, human review required, performance gate
≥2% with paired CI. On pass: Tier N only. On fail: Tier R.

The inherited TunableOp latent numbers fail this gate at step 0, so the
TunableOp result remains Tier R even under the new protocol. Image-level
non-inferiority (SSIM 0.9957 at 40 steps) does not override the latent gate.

## H07.3 Remaining experiments

The QIR-1.1 36 `NOT_RUN` rows were re-listed with their unrelated score columns
cleared (`REMAINING_EXPERIMENT_RECONCILIATION.csv`). Related closure in this
window:

* **Q01 shared quantization** — real points measured:
  3 GEMM / 3 quantization (XOR-only) and 1 GEMM / 1 quantization (fused QKV).
  The 3 GEMM / 1 quantization point is **NOT_RUN**: the QIR fusion node and the
  stock ComfyUI path both consume dynamic per-row activation scales, and a
  shared-quantization variant needs a new activation layout that was not built.
  The two measured points show the fused variant saves ~1.4–4.7% of DiT; the
  missing point cannot be inferred from them.
* **Attention/VAE-related NOT_RUN** (A01/A02/A05/A06/A07/A08, M02/M03/M08/M09/
  M11, F03/F05/F07) — statuses remain NOT_RUN; the H02/H03 results cover part
  of A01/A02 (tile/schedule) and A05 (analysis) with negative/partial outcomes.
* **TeaCache/TaylorSeer/Sparse attention** — not executed; no resource was
  diverted from the core attention/VAE experiments.

## Negative and partial results kept

* BF16 TunableOp: fast, Tier R (latent divergence).
* Forced INT8 block 0: faster, Tier R (image quality).
* Attention schedule search: five measured negatives.
* Split-KV: not implementable through the public API / no occupancy benefit.
* Quantization fusion: measured overhead, not implemented.
