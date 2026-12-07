# GPU09 — Final Integration, Scientific Qualification & Physical E2E

## 1. Selected candidates

| Profile | Candidate | Tier | Admission |
|---|---|---|---|
| QIR-SAFE | Fused QKV + XOR GEMM (INT8) | S | **ADMITTED (opt-in)** |
| QIR-NUMERIC | BF16 TunableOp | R | **NOT_ADMITTED** (latent gate) |
| QIR-MEMORY | tiled VAE 2048² | N/Memory | ADMITTED as memory profile |
| QIR-EXPLORATORY | reduced steps / INT4 etc. | — | NOT_RUN / CAPABILITY_ONLY |

## 2. Combination and ablation

| 1024² INT8 | DiT | Δ | cached | pixels |
|---|---:|---:|---:|---|
| Baseline | 7.400 | — | 918 ms | ref |
| XOR GEMM | 7.164 | −3.2% | 889 ms | exact |
| Fused QKV | 7.2935 | −1.44% | 905 ms | exact |
| Fused QKV + XOR | **7.050** | **−4.73%** | **873.5 ms** | exact |

The gains are additive; no overlap, dispatch conflict, or numerical conflict was
observed. No multiplied-speedup claim is made.

## 3. Full numerical trajectory

- INT8 XOR / fused+XOR: 8/8 DiT outputs SHA256 identical; final PNG pixels
  identical across seeds, prompts, resolutions and server processes (file hash
  differs only by workflow metadata node ids).
- BF16 TunableOp: 8-step trajectory diverges (max|Δ| 2.07, cosine 0.9984) → Tier R;
  40-step image LPIPS 0.0024 / SSIM 0.9957; p3 OCR exact.
- Forced CK: rejected. Tiled VAE: Tier N/Memory, SSIM ≥0.994.

## 4. Image / typography

- p1/p2/p3 × 3 seeds at 1024² INT8: pixel exact baseline vs candidate.
- p3 expected text: `星际远航2026年10月30日全球上映`; RapidOCR reads it exactly in
  INT8 base/cand and BF16 base/cand (CER 0). Human review PENDING.
- 24-prompt/72-sample extension: NOT_RUN.

## 5. Physical matrix (Contract B, frozen cond)

| Resolution | INT8 base | INT8 cand | Δ | BF16 |
|---|---:|---:|---:|---:|
| 512² | 1.842 s | 1.784 s | −3.2% | — |
| 768² | 3.926 s | 3.778 s | −3.8% | — |
| 1024² | 7.399 s | 7.154 s | −3.3% | 12.52→10.49 s |
| 1536² | 19.153 s | 18.626 s | −2.8% | — |
| 2048² | 41.393 s | 40.634 s | −1.83% | 90.45 s (TunableOp) |
| 1024×768 | 5.323 s | 5.137 s | −3.5% | — |
| 1536×1024 | 11.633 s | 11.277 s | −3.1% | — |

All INT8 cells pixel exact; VRAM from 10.3 GB (512²) to 27.2 GB (2048², untiled VAE).

## 6. Stability / recovery

See `STABILITY_SOAK_REPORT.md` and `campaign/qir-kernel-1.1/SOAK_SUMMARY.json`.
The soak uses prompt/seed variation and 2048² tiled VAE 1024. Historical 1.0
30/5 soak is not reused as this candidate's denominator. OOM/crash injection is
reported truthfully as NOT_RUN if not performed.

## 7. Independent assurance

- Independent recompute: `python -m bench.qir_kernel_lab.cli recompute` recomputes
  medians from raw `record.json`, not scoreboards.
- Mutation gate: cfgs 40–43 must fail; see `AUTOTUNE_LEDGER.jsonl` and
  `KERNEL_RACE_QUALIFICATION.json`.
- Unit/CPU tests: `pytest tests/qir_kernel_lab -q` (framework), plus the 1.0 test
  suite for integration compatibility.
- License review: QIR code MIT/Apache-compatible; comfy-kitchen/comfyUI upstream
  licenses preserved; no model weights committed.
- Same-agent self-check is explicitly labeled **SAME_AGENT_SELF_CHECK**.
