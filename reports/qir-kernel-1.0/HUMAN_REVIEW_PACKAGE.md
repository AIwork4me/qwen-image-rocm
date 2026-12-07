# Human Quality Review Package — PENDING

**Status: PENDING_HUMAN_REVIEW.** No human verdict has been provided. This file
is a template and an index, not a quality PASS.

## Paired material

- 1024² p3 poster, baseline vs fused grid:
  `artifacts/qir-kernel-1.0/grid_1024_baseline_vs_fused_p3_seed42.jpg`
- Individual full-resolution JPEGs:
  - baseline `REF-TURBO-INT8-8-1024-p3-seed42.jpg`
  - fused QKV `QIR-S1-FUSED-QKV-1024-p3-seed42.jpg`
  - fused+CK `QIR-S1-CK-FUSED-1024-p3-seed42.jpg` (Tier R, for reference only)
  - BF16-40 baseline / fused
  - 2048² baseline / fused
- Raw PNGs (all prompts × seeds) are in
  `bench/results/linux-w7900/raw/<run_id>/` and are hash-indexed; selected
  JPEGs are committed to control repository size.

## Frozen expectations

p3 on-image text: `星际远航2026年10月30日全球上映`.
RapidOCR PP-OCR normalized exact on 24/24 evaluated p3 images, CER 0.000.
Human reviewers should inspect the native-resolution title/subtitle crop for
stroke integrity, spacing, and any glyph corruption; OCR exactness does not
guarantee visual quality.

## Scoring template (per pair)

| Item | 无感 | 略降 | 不可接受 | Notes |
|---|---|---|---|---|
| p1 中文自然场景 | [ ] | [ ] | [ ] | composition, color, artifacts |
| p2 English scene | [ ] | [ ] | [ ] | detail, artifacts |
| p3 中文排版 | [ ] | [ ] | [ ] | title/subtitle legibility |
| p3 英文/数字排版 | [ ] | [ ] | [ ] | date string |
| 2048² detail | [ ] | [ ] | [ ] | if reviewed |
| INT8 TE variant (24 GB) | [ ] | [ ] | [ ] | p1 略降 / p3 risk historically |

Reviewer: ________  Date: ________  Signature: ________

## Important context

The normal pipeline baseline is not reproducible across processes (TE
nondeterminism; same prompt/seed LPIPS up to 0.051). Pairs must be judged with
that noise floor in mind, or with frozen conditioning. The historical Linux
BEST verdict remains PENDING; this package does not change it.
