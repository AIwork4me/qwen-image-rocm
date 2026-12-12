# Report 3 — Full Operator Leaderboard (Track P, E0045-E0049)

5 independent processes × 10 warmup + 30 timed iterations, complete operator
latency from product layout (1,N,H*D) bf16 in/out, CUDA-event timing,
ABBA interleaved ordering. Unit: ms (mean over 150 samples; cv across all).

| Backend | 1024² (BDU) | 1920×1088 (UPL) | 1536×2048 (BDA) | 2752×1536 (RLG) | Geomean rank | Quality |
|---|---|---|---|---|---|---|
| **FA02 official Triton AMD FA2** | **4.210** | **17.928** | **37.868** | **77.673** | **1** | NUMERICALLY_QUALIFIED |
| A7 PERF (T7) | 5.094 | 18.236 | 42.978 | 79.637 | 2 | E2 vs v1 (0.135% bits) |
| A7 STRICT (T4) | 5.660 | 20.070 | 46.166 | 90.267 | 3 | bitwise == A7 v1 |
| FA05 RDNA3 rocwmma* | 9.464 | 41.255 | 87.697 | 175.621 | 4* | NUMERICAL_FAIL (frozen gate) |
| FA01 CK | — | — | — | — | n/a | BUILD_BLOCKED (version skew, evidence logged) |
| FA03/FA04 SDPA | — | — | — | — | n/a | cannot execute on this wheel (E0038-E0040) |

Geomean A7-speedups (FA/A7): STRICT vs FA02 = 0.828, PERF vs FA02 = 0.914,
STRICT vs FA05 = 1.888, PERF vs FA05 = 2.085.

## Track T (tuned, E0050-E0054)
FA02 with official `FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=on`: means within
noise of Track P (e.g. BDU 4.236 vs 4.210; RLG 77.650 vs 77.673) — the shipped
gfx1100 default config IS its tuned configuration; no material autotune gain.
A7 side frozen per protocol. FA05 bounded sweep (E0060): best Br128/Bc128 gives
only 1.6-7% over its default on neighbor shapes — cannot alter any ranking
(full 5-process rerun waived as non-decision-relevant, sweep evidence retained).

## Pure kernel latency (Ranking 3, kernel-only column)
| WP | A7 STRICT | A7 PERF | FA02 | FA05 |
|---|---|---|---|---|
| BDU | 4.768 | 4.573 | **4.123** | 9.236 |
| UPL | 18.493 | **16.524** | 18.048 | 44.027 |
| BDA | 41.395 | **37.625** | 37.933 | 93.324 |
| RLG | 80.056 | **71.405** | 77.656 | 187.016 |

A7 PERF's kernel is fastest at UPL/BDA/RLG (up to −8.1% vs FA02 at RLG);
FA02's kernel leads only at BDU. The operator-level loss comes from the
BHSD↔product layout conversions A7 pays and FA02 (BSHD-native) does not.
