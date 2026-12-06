# QIR-KERNEL-1.0: RDNA3 DiT Kernel Acceleration, Numerically Safe Operator Fusion & Linux Radeon Portability

Stacked Draft research PR on top of the Linux W7900 lab branch (PR #8 head
`538aca6e…`). It does **not** modify or merge PR #8, and does not change the
Windows production configuration.

## Scope and environment

- Physical AMD gfx1100 48 GB (W7900 class), ROCm HIP 7.2.53211,
  torch 2.10.0+rocm7.2.4, ComfyUI 0.43.0 `b5a4321`, comfy-kitchen 0.2.40.
- Frozen contract: Qwen-Image 2.1 Turbo INT8 ConvRot, 8-step Euler/Simple,
  CFG 1.0, 1024²/2048²; BF16 40-step and BF16 turbo 8-step controls.
- Historical results are kept separate; the fresh INT8 baseline reproduces
  9.02 s (1 s polling) / 8.535 s (0.1 s polling).

## K00–K06 completion matrix

| Phase | Status | Key deliverable |
|---|---|---|
| K00 baseline/contract | PASS | four fresh baselines, SHA-pinned model identity, persistence report, 2048² baseline |
| K01 profiling | PASS | real one-step traces (98.9%/99.5% GPU busy), GEMM inventory, INT8 ConvRot RCA, roofline |
| K02 fused QKV | PASS (Tier S), admission FAIL | single-stream 3→1 QKV, bitwise 8/8 steps both precisions, +1.46% DiT INT8 |
| K03 GEMM research | PARTIAL/NEGATIVE | measured library ceiling ~85 TOPS; sweep tool inconclusive (layout RCA); no admitted GEMM change |
| K04 attention/block fusion | PARTIAL/NEGATIVE | checkpoint already CK 31/32; forced CK Tier R; compile rejected by GPU busy |
| K05 numerical/quality | PASS with PENDING human | fixed-cond Tier S, baseline TE nondeterminism, OCR CER 0, 9/9 mutation tests |
| K06 integration/portability | COMPLETE (guide) | full 1024/2048 matrix, memory study, XTX migration guide, Draft PR |

## Real measured results

| Configuration | DiT median | Δ DiT | Total median | Δ total | Quality |
|---|---:|---:|---:|---:|---|
| REF-TURBO-INT8-8 1024² | 7.400 s | — | 8.535 s | — | frozen reference |
| QIR-S1-FUSED-QKV 1024² | 7.292 s | **+1.46%** | 8.446 s | +1.04% | Tier S (fixed cond), pixels exact |
| QIR-S1-FUSED-QKV-BF16 1024² | 12.358 s | +1.18% | 13.829 s | +0.10% | Tier S |
| QIR-S1-CK-FUSED 1024² | 7.212 s | +2.57% | 8.308 s | +2.66% | **Tier R, rejected** |
| REF-TURBO-INT8-2048 | 41.324 s | — | 45.763 s | — | 44.19 GB device peak |
| QIR-S1-FUSED-QKV-2048 | 41.507 s | −0.44% | 45.704 s | +0.13% | negative/mixed |

**Admission: NONE_ADMITTED.** The Tier-S candidate is 1.46% < the
pre-registered 2.0% DiT gate and the client-E2E CI includes zero; the 2.57%
combination is Tier R. No production default is changed.

## Important findings

1. Qwen-Image 2.1 is single-stream, not the dual-stream six-projection form in
   the brief; the real fusion is `to_q/to_k/to_v` 3→1.
2. The INT8 ConvRot path is a real INT8 WMMA GEMM with fused rotation/
   quantization/scale epilogue; there is no BF16 weight dequantization to fuse.
3. Forced CK attention only changes block 0 (checkpoint already selects CK for
   blocks 1–31) — explains the historical LF2=LF3, and it is Tier R.
4. The baseline is not reproducible across processes because the TE attention
   reduction is nondeterministic (same prompt/seed LPIPS up to 0.051). Fixed
   conditioning is required for numerical qualification.
5. 24 GB RX 7900 XTX: all-resident weights (~24.3 GB) already exceed capacity;
   2048² needs ~20 GB scratch reduction. No XTX physical result is claimed.

## Evidence index

- `reports/qir-kernel-1.0/FINAL_REPORT_ZH.md` (full Chinese report)
- `reports/qir-kernel-1.0/EXECUTIVE_SUMMARY_EN.md`
- `reports/qir-kernel-1.0/FINAL_VERDICT.json`
- `docs/qir-kernel-1.0/` (K00 audit, K01 profiling, INT8 RCA, K02/K03/K04/K05,
  XTX migration guide, 24 GB budget)
- `bench/results/qir-kernel-1.0/` (scoreboards, trajectories, OCR, mutation,
  paired bootstrap)
- `bench/qir_kernel/` (runner, trace, numerics, imagery, microbench, soak)
- `integrations/comfyui/qir_fusion/` (opt-in node) and `tests/qir_kernel/`
- per-request JSON records for all headline runs

## Risks / limitations

- W7900 only; 7900 XTX 24 GB is a design, not a physical qualification.
- Human quality verdict PENDING; no human review was fabricated.
- TE nondeterminism prevents end-to-end bitwise claims under the normal
  pipeline; controlled conditioning is used for the numerical proof.
- hipBLASLt/rocBLAS sweep tool layout validation failed; those numbers are
  rejected as inconclusive.
- Soak counts are disclosed as executed (see STABILITY_SOAK_REPORT.md).

## Reproduction

See `docs/qir-kernel-1.0/REPRODUCE.md` and the migration guide; all final
numbers can be recomputed from raw JSON with
`python -m bench.qir_kernel.scoreboard`.
