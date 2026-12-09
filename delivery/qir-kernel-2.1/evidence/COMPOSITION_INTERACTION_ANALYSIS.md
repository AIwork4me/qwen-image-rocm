# Composition interaction analysis (corrected 2026-12-09)

For A=stock, B=GEMM only, C=VAE only, D=combined:
`Interaction = B + C - A - D`.

The earlier statement "absolute interaction is below 0.25 s in every measured
resolution" was **incorrect**. It is only true for 4 of the 8 Q24 configurations.
The original table is retained in git history; the per-configuration status below
supersedes it. Values are recomputed from
`bench/results/qir-kernel-2.1/q24_composition/COMPOSITION_RAW_RESULTS.jsonl` by
`bench/qir_kernel_21/q30/build_closure_evidence.py`.

| Resolution | Steps | A Stock | B GEMM | C VAE | D Combined | Reduction | Interaction | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1024x1024 | 24 | 38.7566 | 32.9395 | 38.3721 | 32.3872 | 16.434% | 0.1678 s | NEAR_ADDITIVE_OBSERVATION |
| 1024x1024 | 40 | 63.9391 | 53.7584 | 63.2939 | 53.3598 | 16.546% | -0.2466 s | NEAR_ADDITIVE_OBSERVATION |
| 1536x1152 | 24 | 75.8565 | 66.9872 | 75.2956 | 66.4619 | 12.385% | -0.0356 s | NEAR_ADDITIVE_OBSERVATION |
| 1920x1088 | 24 | 96.4021 | 86.8640 | 95.6404 | 86.1391 | 10.646% | -0.0368 s | NEAR_ADDITIVE_OBSERVATION |
| 2048x1536 | 24 | 172.5267 | 160.4204 | 171.7728 | 161.8582 | 6.184% | -2.1917 s | NEGATIVE_INTERACTION_OBSERVATION |
| 1536x2048 | 24 | 172.5312 | 160.3480 | 175.3483 | 159.7953 | 7.382% | +3.3698 s | POSITIVE_INTERACTION_OBSERVATION |
| 2048x2048 | 24 | 319.8335* | 278.2938 | 276.3141 | 273.7837 | 14.398%* | -39.0093 s | CONFOUNDED_MEASUREMENT_ORDER_ALLOCATOR |
| 2752x1536 | 24 | 279.1725 | 264.1100 | 277.4120 | 265.9081 | 4.751% | -3.5586 s | NEGATIVE_INTERACTION_OBSERVATION |

\* 2048x2048 has two measured A values in the raw records: `C07` 323.2156 s and
`C07b-clean` 319.8335 s. Using the clean A gives the 14.398% A/D observation;
using the original A gives (323.2156-273.7837)/323.2156 = 15.289%. Neither is a
controlled commercial benefit because order/allocator sensitivity is present.
The factorial estimate uses `B+C-D = 280.8242 s` and yields 2.507%; that
baseline is **derived from an additivity assumption**, not independently
measured. 2048x2048 is therefore
`NOT_ESTABLISHED_CONTROLLED_REMEASUREMENT_REQUIRED` and must not be used in
promotion.

The interaction observations do not establish causality. No independent
repetition set is available for the negative/positive interaction resolutions.
Full machine-readable data: `reports/qir-closure-2.2/RECOMPUTED_COMPOSITION_SCOREBOARD.csv`.
