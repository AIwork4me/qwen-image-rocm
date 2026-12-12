# Report 4 — A7 vs Strongest Public FlashAttention (Track P formal)

Strongest public competitor on all four workpoints: **FA02 official Triton AMD
FlashAttention-2** (flash-attn 2.8.4 + AITER dao_ai, gfx1100 branch).

Speedup = FA02 latency / A7 latency (>1 = A7 faster). Process-mean paired
bootstrap CI95 (B=10000), 5 processes each.

| Resolution | Best Public FA | Public FA ms | A7 STRICT ms | A7 PERF ms | STRICT speedup | PERF speedup | STRICT CI95 | PERF CI95 | Winner |
|---|---|---|---|---|---|---|---|---|---|
| 1024² | FA02 | 4.210 | 5.660 | 5.094 | 0.744 | 0.826 | [0.670,0.828] | [0.766,0.895] | FA02 / FA02 |
| 1920×1088 | FA02 | 17.928 | 20.070 | 18.236 | 0.893 | 0.983 | [0.887,0.899] | [0.970,0.997] | FA02 / equivalent |
| 1536×2048 | FA02 | 37.868 | 46.166 | 42.978 | 0.820 | 0.881 | [0.801,0.841] | [0.835,0.936] | FA02 / FA02 |
| 2752×1536 | FA02 | 77.673 | 90.267 | 79.637 | 0.861 | 0.975 | [0.845,0.881] | [0.948,1.001] | FA02 / inconclusive |

## Verdicts (pre-registered bands, FAC30)
- A7 STRICT: **PRACTICALLY_BEHIND on 4/4** (CI high < 0.95 everywhere).
- A7 PERF: PRACTICALLY_BEHIND (BDU, BDA), PRACTICALLY_EQUIVALENT (UPL),
  INCONCLUSIVE-at-threshold (RLG, point 0.975, CI touches 1.001).
- Geomean: STRICT 0.828×, PERF 0.914× — A7 does not reach parity at
  operator level on any reading.

## Best-of-public composition note
Only one public implementation (FA02) is qualified on all four workpoints,
so best-of-public = FA02 itself; no ideal-composite inflation applies.
FA05 qualifies for perf only (fails numerics), FA01/FA03/FA04 non-runners.

## Memory cost
Peak device usage during operator runs ≤ ~2.5 GiB for every backend (tiled
attention, no score materialization) — no meaningful VRAM differentiator;
full-model residency remains out of scope on this host (safety policy).
