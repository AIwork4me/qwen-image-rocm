# K05 — Numerical & Scientific Qualification

## 1. Qualification tiers (pre-registered)

The frozen contract is `campaign/qir-kernel-1.0/QUALITY_CONTRACT.json`
(Tier S / Tier N / Tier R, admission thresholds, mutation list), written before
any candidate result was inspected.

## 2. The baseline itself is not reproducible across processes

This is the most important quality finding of the campaign. Two independent
fresh-server runs of the **same** frozen baseline (same prompt, seed, sampler,
scheduler, weights) produce different images:

| Baseline vs baseline (12 paired images) | median | min | max |
|---|---:|---:|---:|
| LPIPS(AlexNet) | 0.0116 | 0.0034 | 0.0510 |
| SSIM | 0.9835 | 0.9457 | 1.0 |
| PSNR (dB) | 30.04 | 26.12 | 44.08 |
| pixel-exact | 0 / 12 | — | — |

The cause is the Qwen3-VL text encoder: with frozen conditioning both INT8 and
BF16 DiT paths reproduce **bit-for-bit** across processes, but two normal TE
executions produce different context tensors (max |Δ|=0.25, cosine 0.99998),
which the diffusion trajectory amplifies to the image differences above. The
TE runs AOTriton/flash SDPA whose reduction is not deterministic across
processes for this shape. This is a property of the frozen baseline, not of any
QIR optimization. It means:

- a single baseline-vs-candidate image pair is **confounded by TE noise**;
- the earlier historical "INT8 near-lossless LPIPS 0.005–0.031" band overlaps
  the baseline noise floor and cannot by itself prove the INT8 change is
  lossless;
- controlled numerical claims must freeze the conditioning (done below), or
  the TE must be made deterministic.

## 3. Controlled numerical qualification (frozen conditioning)

Two independent server processes, same saved text conditioning, same initial
noise (verified bitwise at step 0).

| Comparison | Inputs bitwise | Outputs bitwise | Final pixels | Tier |
|---|---|---|---|---|
| INT8 fused QKV vs INT8 baseline | 8/8 steps | 8/8 steps | exact (MAE 0, PSNR ∞, SSIM 1.0) | **S** |
| BF16 fused QKV vs BF16 baseline | 8/8 steps | 8/8 steps | exact | **S** |
| Forced CK all blocks vs baseline | step 0 yes; later no | 0/8 | SSIM 0.976, LPIPS 0.0246 | **R** |

Forced CK trajectory: final-step latent max |Δ|=1.0898, cosine 0.99667;
the pre-registered Tier-N gate requires max |Δ|≤0.05 and cosine≥0.9999.
It also fails the image gate (SSIM≥0.995, PSNR≥35 dB, LPIPS≤0.010). CK is
therefore rejected as a production change despite its 1.02% DiT gain.

Per-step latent/output hashes and ULP distributions are in
`bench/results/qir-kernel-1.0/DENOISING_TRAJECTORY_MATRIX.csv` (generated from
`/opt/work/traces/*`; the raw tensors are indexed in the artifact manifest).

## 4. Real-weight / boundary validation

The fused-QKV operator was exercised with the real production weights, real
shapes, both precisions, and the prefix-cached (target-only M=4096) path as well
as the first full-sequence step. Non-contiguous fallback and unsupported-shape
paths are guarded (`QIR_FUSE_QKV` is fail-closed: mixed layouts / mixed convrot
raise and ComfyUI falls back by not enabling the node). INT8 with different
convrot group sizes raises instead of silently concatenating.

## 5. Image quality (normal pipeline, paired 3 prompts × 3 seeds + fresh arm)

| Comparison | LPIPS median | LPIPS max | SSIM median | SSIM min | PSNR median |
|---|---:|---:|---:|---:|---:|
| baseline vs baseline (noise floor) | 0.0116 | 0.0510 | 0.9835 | 0.9457 | 30.04 |
| fused QKV vs baseline | 0.0102 | 0.0534 | 0.9880 | 0.9385 | 30.83 |
| forced CK vs baseline | 0.0146 | 0.0824 | 0.9854 | 0.9072 | 31.23 |
| fused+CK vs baseline | 0.0134 | 0.1472 | 0.9795 | 0.8475 | 30.28 |

The fused candidate is indistinguishable from the baseline noise floor (and
slightly better on the medians by chance); CK and fused+CK add a small but
detectable tail (LPIPS max 0.08–0.15, SSIM min 0.85–0.91).

## 6. Typography OCR

Frozen expected on-image text for p3: `星际远航2026年10月30日全球上映`
(title + date + subtitle), normalized with NFKC and punctuation/space removal.
RapidOCR PP-OCR reads **exactly** that string on all 24 p3 images evaluated
(baseline repeats, fused, CK, fused+CK): CER 0.000, normalized exact 24/24.
This supports typography preservation for these candidates, but does not
replace the human three-tier verdict.

## 7. Human quality gate

**PENDING_HUMAN_REVIEW.** No human verdict was provided or fabricated. The
review package (`HUMAN_REVIEW_PACKAGE.md`) lists paired grids and native-res
poster crops with the 无感 / 略降 / 不可接受 template. The historical Linux BEST
remains PENDING_HUMAN_REVIEW; nothing in this campaign changes that.

## 8. Statistical assurance

- 9 paired measured runs per 1024² config (3 prompts × 3 seeds), fresh server,
  paired by prompt/seed; 5000-resample paired bootstrap of the median.
- INT8 fused: DiT −0.108 s (1.46%), 95% CI [−0.112,−0.055] — significant;
  client E2E −0.106 s (1.24%), CI [−0.285,+0.048] — **includes zero** because
  of client/poll jitter and outliers. No tail-latency claim (n=9).
- BF16 fused: DiT −0.147 s (1.18%), CI [−0.195,−0.141]; total CI includes zero.
- CV: DiT 0.15–0.32%; step 0.07–0.11%; image metrics are the dominant variance,
  not timing.
- Non-inferiority cannot be concluded from "no significant difference"; it is
  concluded from the controlled bitwise/pixel identity plus the noise-floor
  comparison.

## 9. Mutation / negative controls

9/9 synthetic mutation tests pass; end-to-end controls detect wrong seed
(SSIM 0.354), wrong weights/precision (SSIM 0.926), forced CK
(max |Δ|=1.09), wrong conditioning, and CPU fallback. Details:
`bench/results/qir-kernel-1.0/MUTATION_TEST_RESULTS.json`.

## 10. Verdict

- Tier S: fused QKV, both precisions (controlled conditioning; pixel-exact).
- Tier N: none admitted beyond the S candidate.
- Tier R: forced CK (and fused+CK).
- Human review: PENDING.
- Performance admission: **FAIL** for the S candidate (1.46% DiT < 2.0%
  pre-registered gate; E2E CI includes zero). No production default is changed.
