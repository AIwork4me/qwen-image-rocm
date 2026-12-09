# BF16 Fused QKV — Residency Report

| Strategy | GPU bytes | Safety | 24GB feasibility | Status |
|---|---:|---|---|---|
| Duplicate layout | original 3.0 GiB + fused 3.0 GiB = +3.0 GiB | original retained | 1024² 19.8→~22.8 GiB sampled; tight | Not built |
| Replace layout | +0 GiB | requires transactional rollback and weight reload | best, but lifecycle unproven | Not built |
| Lazy per-block | up to +96 MiB/block | must invalidate on weight reload | plausible | Not built |
| CPU canonical + GPU fused | +3.0 GiB GPU, CPU canonical | original recoverable | feasible if CPU memory budget allows | Not built |

The base model is 13.253 GiB; QKV is 3.0 GiB (32 blocks × 96 MiB). The QIR2.1
1024²/24 sampled peak is 19.835 GiB, so a duplicated fused QKV leaves little
24GB margin; MLP duplication (+9 GiB) is not feasible. No fused lifecycle is
established, so fused QKV remains research-only.
