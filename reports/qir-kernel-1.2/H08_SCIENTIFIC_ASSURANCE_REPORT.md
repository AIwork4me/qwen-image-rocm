# H08 — Full Scientific Assurance & Kernel Lab v2 Qualification

Status: **PASS_WITH_DECLARED_LIMITS** (all executed gates pass; the 72-sample
expanded set, human review and Contract C are not complete).

## 1. Full denoising trajectory (2048², 8 steps, frozen conditioning)

Reference = QIR-SAFE 1.1 (stock attention/VAE). Candidate = QIR12 (CTA_Q=64
attention + exclusive residency + stage empty_cache + T=1 conv2d VAE).

| step | bitwise | max abs | SHA256(A) | SHA256(B) |
|---|---:|---:|---|---|
| 0 | yes | 0.0 | 4a8df7ddaa732ead | 4a8df7ddaa732ead |
| 1 | yes | 0.0 | f109656b51352f33 | f109656b51352f33 |
| 2 | yes | 0.0 | c2dbecb09cf3acec | c2dbecb09cf3acec |
| 3 | yes | 0.0 | 6632dfd9d8159ae2 | 6632dfd9d8159ae2 |
| 4 | yes | 0.0 | ad2228acb397033b | ad2228acb397033b |
| 5 | yes | 0.0 | 34e21e36a8428654 | 34e21e36a8428654 |
| 6 | yes | 0.0 | 7db3858c1b9dbd83 | 7db3858c1b9dbd83 |
| 7 | yes | 0.0 | 8826a21bddb52125 | 8826a21bddb52125 |

Final image bitwise: **yes** (`artifacts/h08/trajectory_compare.json`).

## 2. Mutation gate (real detection, not status strings)

Attention (`ATTENTION_MUTATION_RESULTS.json`), real 2048² dump:

| mutation | detected | max abs vs control |
|---|---:|---:|
| wrong scale ×1.5 | yes | 9.14 |
| swapped K/V | yes | 19.52 |
| missing 64-key tile | yes | 3.41 |
| duplicated 64-key tile | yes | 1.09 |
| wrong mask (last 512 keys dropped) | yes | 11.20 |
| wrong head permutation | yes | 19.01 |

VAE (`VAE_MUTATION_RESULTS.json`):

| mutation | detected | PSNR | LPIPS |
|---|---:|---:|---:|
| real tiled boundary offset (seam evaluator) | yes | — | seam 0.118 > 2/255 |
| synthetic 8 px shift | yes | 17.68 dB | 0.096 |
| missing 512² output region | yes | 14.01 dB | 0.053 |
| RGB channel swap | yes | 10.66 dB | 0.286 |
| colour gain/offset | yes | 28.41 dB | 0.008 |

## 3. Cache and cross-request isolation

* Soak image p2 seed1001 (candidate, exclusive, in a multi-prompt server) is
  **bitwise identical** to the same prompt/seed generated in a fresh process
  (`repro_p2b`), and to the stock-path baseline (`base_p2b`, standard 3D VAE,
  DiT resident).
* Soak image p3 seed1002 is **bitwise identical** to its stock-path baseline.
* The 30-image soak changes prompt, seed and resolution continuously; no stale
  prefix/conditioning artifacts appeared (all 30 images valid; 0 failures).
  A stale-cache failure would be caught by the same prompt+seed reproduction.

## 4. Expanded image set — partial, declared

The mission's 24 prompts × 3 seeds (72 paired) was **NOT completed**. Real
denominator in this window:

* 1024²: 20 paired images across 3 frozen prompts with changing seeds
  (p1/p2/p3), candidate vs stock-path baseline (p2/p3 verified bitwise; p1
  covered by the 3-seed baseline and the trajectory).
* 2048²: 5 images across 3 prompts with changing seeds (candidate; peak and
  validity), no matched baseline pair at 2048² for p2/p3.
* Historical core 3 seeds × 1024/2048 for p1: complete and pixel-exact.

No claim of "72/72" is made. Prompt diversity is limited to the three frozen
text conditioning files (new prompts require the TE; Contract C is not
established).

## 5. Human quality gate

**PENDING_HUMAN_REVIEW.** No human reviewer was available; no synthetic review
is reported. The blind package layout is specified in
`HUMAN_REVIEW_PACKAGE.md`.

## 6. Independent recompute

`reports/qir-kernel-1.2/INDEPENDENT_RECOMPUTE_REPORT.md` is regenerated from raw
runner records (not summaries) by `bench/qir_kernel_lab/recompute12.py`:
baseline medians, attention bench medians/p95, VAE node records, soak per-shape
statistics. Because the same agent performed the runs and the recompute, it is
labelled **SAME_AGENT_SELF_CHECK**, not an independent third-party audit.
