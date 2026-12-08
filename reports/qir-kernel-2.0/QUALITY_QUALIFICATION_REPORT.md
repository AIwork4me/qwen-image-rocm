# QIR-KERNEL-2.0 — Quality Qualification Report

**Quality class: EXACT (decoded pixel and DiT trajectory) on all measured
points.**

## 1. Pre-registered contract

See `QUALITY_CONTRACT_V1.json`. The contract was frozen before the full
multi-seed/poster/profile evaluation. Disclosure: a 1024x1024/24-step smoke
comparison had already been seen; the contract's perceptual margins are standard
non-inferiority values, not tuned to candidate output.

## 2. Operator-level

* 15 real Qwen-Image 2.1 BF16 GEMM shapes, real weights:
  `torch.equal` between stock and exact for every shape.
* Real activation rows captured from a live 1024x1024 cached step (first 256
  rows of qkv/gate_up/down): bitwise identical. The 52-token prefix shapes are
  not in the product table and stay stock.
* 960-row solution ledger: 74 bitwise survivors per representative shape.
* No NaN/Inf.

Evidence: `evidence/GEMM_SELECTION_W7900.jsonl`,
`evidence/GEMM_MICROBENCH_W7900.csv`,
`evidence/REAL_ACTIVATION_BITWISE.json`.

## 3. Full DiT trajectory

1024x1024 / 24 steps: all 24 DiT forward outputs and their inputs are bitwise
identical (`evidence/DIT_TRAJECTORY_BITWISE.json`). This is stronger than
final-image equality.

## 4. Image-level

| configuration | decoded pixels | PNG file bytes |
|---|---|---|
| 1024x1024 / 24 | identical (`9ac1…` pixel SHA) | **different** (metadata) |
| 1024x1024 / 40 | identical | different |
| 1024x1024 / 24 seed 1337 | identical | different |
| 1024x1024 / 24 poster p3 | identical | different |
| 1536x1152 / 24 | identical | different |
| 1920x1088 / 24 | identical | different |
| 1536x2048 / 24 | identical | different |
| 2752x1536 / 24 | identical | different |

This demonstrates why PNG file SHA must not be used as quality evidence; the
four independent baseline processes also had identical pixels but four different
PNG file hashes.

## 5. Text / task

Poster prompt p3: baseline and exact OCR text are identical; expected text
「星际远航 2026年10月30日 全球上映」 reads with CER 0.0 for both. T2I
architecture/scene prompts are pixel-identical, so all prompt-level constraints
are inherited exactly.

Native image editing: the product editing source and checkpoint were not
available; no editing quality claim. Status
`INTEGRATION_NOT_PHYSICALLY_VERIFIED`.

## 6. Human review

`HUMAN_REVIEW_PACKAGE/` contains blind A/B sheets for the measured pairs.
Because every measured pair is pixel-identical, a reviewer cannot distinguish
them on these points. Human review is still needed for unmeasured editing,
long-prompt and product-queue cases. Status: `HUMAN_REVIEW_PENDING`.

## 7. Verdict

| gate | verdict |
|---|---|
| Operator bitwise | PASS (measured) |
| Trajectory bitwise | PASS (1024/24) |
| Decoded pixel exact | PASS (all measured) |
| OCR/task | PASS (measured poster) |
| Human review | HUMAN_REVIEW_PENDING |
| Editing semantics | NOT_ESTABLISHED |
| Quality class | **EXACT** for measured points |

No quality gate was relaxed to obtain a performance PASS.
