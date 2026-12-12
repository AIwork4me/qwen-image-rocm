# Report 6 — Numerical Quality Matrix (FAC17-FAC20, E0044 pilot full numerics)

Reference: independent fp32 chunked attention (q_chunk 2048 / kv_chunk 512,
full sequence, no truncation), per-chunk synchronized (INCIDENT-001 protocol).

| Backend | Relative L2 | RMSE | ULP distribution (beyond 1-ULP RMS-floor) | NaN/Inf | Bitwise reference | Verdict |
|---|---|---|---|---|---|---|
| A7 STRICT (T4) | 0.00227–0.00231 | 2.4e-3-class | 2e-5–5e-5 (0.002–0.005%) | 0 | == A7 v1 (T4 anchor, 100%) | NUMERICALLY_QUALIFIED (+ BITWISE_EQUIVALENT_TO_NAMED_BASELINE a7_v1) |
| A7 PERF (T7) | 0.00227–0.00231 | same class | same class | 0 | 0.135% bits vs v1 (historical E0012) | NUMERICALLY_QUALIFIED |
| FA02 Triton AMD | 0.00227–0.00231 | same class | same class | 0 | vs A7 STRICT: rel_l2 2.2e-3-class pairwise; not bitwise (distinct implementation) | **NUMERICALLY_QUALIFIED** |
| FA05 rocwmma | 0.0128–0.0178 | ~1.2e-2 | 41.2–54.8% beyond bound | 0 | rel_l2 vs STRICT 1.3e-2-class | **NUMERICAL_FAIL** (frozen gate rel_l2 ≤ 0.01) |

Cross-implementation agreement at block level (real weights): ≤ 2.0e-4 rel_l2
for all backends vs STRICT variant — divergence concentrates inside the
attention op, not in downstream GEMMs.

## FAC18 — historical gate audit (naming, no threshold change)
- The QIR-A7-F0 "1-ULP gate v2" is NOT a standard ULP distance: it is a
  normalized absolute-error bound with an RMS-scale floor near zero
  (see qaf_common.py numeric_report). Renamed in this mission to
  `beyond_1ulp_rms_floor_ratio` everywhere; historical thresholds and raw
  results retained verbatim (no overwriting).
- New additive evidence per FAC18: true bf16 ULP-distance histograms vs the
  fp32 reference recorded in E0044 raw records (mismatch_ratio field =
  bitwise mismatch fraction vs bf16-rounded reference; histogram-level data
  in raw JSONL). A7 and FA02 sit in the same 2-3e-3 rel_l2 band; FA05's
  41-55% beyond-bound population is what separates it.
- Gate freeze honored: ACCEPTANCE_GATES.json v2.1 written before the first
  formal Track P sample; no modification after seeing results.

## FAC19 — semantics checks (E0044 + E0042 + E0041)
- L ≠ S (4096/4340 … 16512/18428): all qualified backends exact-path, no
  padding fallback for FA02/A7 (FA05 pads internally, mathematically masked,
  cost included in its operator time).
- Determinism: bitwise-identical re-runs within process for A7 STRICT/PERF,
  FA02, FA05 (E0041/E0042/E0044 records).
- Zero-input / large-logit / extreme cases: covered for A7 family in
  QIR-A7-F0 QAF26 (E0035) — inherited; FA02 tail/odd-length behavior
  evidenced by the odd-KV workpoints themselves (4340/9001/12537/18428 are
  non-multiples of every tile size).
- Signed-zero / softmax scale: scale = D^-0.5 passed explicitly to every
  backend; no signed-zero anomalies (counts recorded in E0044 raw).

## Quality classification (FAC20)
- A7 STRICT: BITWISE_EQUIVALENT_TO_NAMED_BASELINE (= A7 v1 / T0).
- A7 PERF: NUMERICALLY_QUALIFIED.
- FA02: NUMERICALLY_QUALIFIED.
- FA05: NUMERICAL_FAIL (perf-eligible only; barred from qualified champion).
- FA01/FA03/FA04: NOT_EVALUATED (did not execute).
