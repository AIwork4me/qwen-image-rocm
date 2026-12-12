# Report 5 — Real DiT Block Leaderboard (FAC21-FAC23, E0055-E0059)

Real Qwen-Image-2.1 bf16 block-0 weights (safe-sliced safetensors read),
cached-prefix replay semantics identical to QIR-A7-F0 E0032 protocol.
5 processes × 10 warmup + 30 timed; whole-block latency, ms (mean).

| Backend | 1024² | 1920×1088 | 1536×2048 | 2752×1536 | VRAM | Quality | Rank |
|---|---|---|---|---|---|---|---|
| A7 PERF | 30.97 | **70.57** | 118.13 | **184.10** | base | E2 | 1 (by hair over FA02) |
| FA02 Triton | **30.91** | 71.10 | **115.45** | 185.53 | ≈base | qualified | 2 |
| A7 STRICT | 30.95 | 72.50 | 122.45 | 193.87 | ≈base | == v1 | 3 |
| FA05 rocwmma* | 35.20 | 94.82 | 165.24 | 285.27 | ≈base | NUMERICAL_FAIL | 4 |

*FA05 shown for completeness; excluded from qualified championship.

Attn-subgraph latency (mean, ms): strict 12.67/35.67/66.89/119.52;
perf 12.30/33.38/62.78/109.00; fa02 11.96/34.25/61.57/111.22;
fa05 17.06/59.59/110.41/210.82.

## Reading
- Whole-block differences between A7 PERF and FA02 are 0.1–2.5% (statistical
  tie territory after Amdahl dilution; attention share ≈ 41–61% by subgraph).
- Operator-level FA02 advantages transfer only partially into blocks: e.g.
  BDA operator gap −12% becomes −2.3% at block level; RLG A7 PERF's kernel
  advantage keeps it marginally ahead end-to-end.
- Block-output numerics: rel_l2 vs STRICT variant ≤ 2.0e-4 for FA02/PERF
  (cross-implementation agreement at block level); FA05 same magnitude.
  Single-block replay only — NOT a full-DiT or image-quality claim.

## Attention-share (Amdahl cross-check, E0055 records)
Subgraph/block ≈ 0.41 (BDU) → 0.61 (RLG), consistent with operator results
and with QIR-A7-F0's historical shares (0.52–0.76 under R0 anchor).
