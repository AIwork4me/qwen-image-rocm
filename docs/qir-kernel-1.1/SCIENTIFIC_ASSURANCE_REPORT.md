# Scientific Assurance Report (QIR-KERNEL-1.1)

**Evaluator identity:** same agent that ran the experiments. This is explicitly
**SAME_AGENT_SELF_CHECK**, not an independent third-party audit.

## What was independently recomputed

- `python -m bench.qir_kernel_lab.cli recompute` recomputes medians from raw
  `ab/*/record.json`, never from the summary scoreboards.
- `tools/build_qir11_scoreboards.py` and `tools/build_qir11_evidence.py` rebuild
  every CSV/JSON from raw records.
- L1 numerical checks use an independent int64 integer reference on sampled rows
  and columns, plus a full-tensor bitwise comparison against comfy-kitchen.
- Mutation configs 40–43 (wrong scale, missing K step, skipped partial tile,
  missing barrier) exercise the verifier and must be rejected.
- Image equality is checked from decoded RGB arrays, not from PNG file hashes
  (ComfyUI PNG metadata includes random workflow node ids).

## Unit / CPU tests

`pytest tests/qir_kernel_lab -q` → 7 passed (matrix completeness, raw-record
identity, pixel hashes, mutation source presence, scoreboard non-emptiness,
verdict schema, no weights/secrets).

## Numerical policy

- Tier S requires operator bitwise, full trajectory bitwise, decoded RGB bitwise.
  INT8 XOR and Fused QKV+XOR satisfy this on all tested shapes/processes.
- Tier N inherited latent thresholds (max|Δ|≤0.05, cos≥0.9999) were **not**
  relaxed. BF16 TunableOp fails them and is Tier R. Its image-level metrics are
  reported but not used to change the gate.
- Tiled VAE is a memory profile with its own cost declaration; it is not a
  performance or bitwise claim.

## Local full suite

`pytest tests -q` → 126 passed, 1 failed. The failure is the inherited
`test_stamp_cache_cannot_mask_corruption`, which passes in GitHub CI but fails on
this container filesystem because two same-size writes can share the stamp
cache's mtime granularity. It is reported as an inherited/local environment
issue, not hidden.

## CI

The stacked base PR #9 has inherited red CI. This branch cannot claim a green
exact-head CI unless it is green at the final delivery commit; the delivery state
records the actual result. Local CPU tests are green.

## Known limitations

- No Contract C (OpenVINO CPU TE) measurement.
- No RX 7900 XTX physical run.
- No independent human quality review.
- 2048² performance is not statistically established at ≥2%.
- Some 85-direction items are NOT_RUN and are not counted as completed.
