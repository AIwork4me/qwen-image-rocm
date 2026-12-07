# GPU03 — MLP-specific INT8 WMMA GEMM Autotuning

## Search space (filtered before benchmarking)

Tile M/N 64/128/256, K 64/128/256, 4/8/16 waves, TM/TN, XOR vs pad LDS,
coalesced vs thread-major staging, group M 1/4/8/16, single vs double LDS buffer,
dual-M, 256-row. Invalid combinations were rejected by LDS (≤64 KiB), registers,
and warp-grid static asserts before any timing.

## Results (real INT8 weights, 10 warmup + 30 timed, median)

| Config | gate_up 4096×24576×4096 | down 4096×4096×12288 | square 4096³ |
|---|---:|---:|---:|
| base 128×128×128 pad (CK) | 86.0 | 85.2 | 80.8 |
| XOR g4 | 90.1 | 88.7 | 85.3 |
| **XOR g16** | **90.3** | **88.8** | **85.4** |
| XOR BK64 | 82.3 | 80.1 | 74.5 |
| XOR BK256 | 79.9 | 79.0 | 76.9 |
| 256-row w16 | 87.8 | 87.0 | 84.0 |
| 256-row w8 (PR340) | 87.9 | 87.2 | 82.9 |
| dual-M (PR338) | 87.4 | 85.9 | 82.8 |
| coalesced XOR | 87.4 | 86.7 | 83.6 |
| LDS double buffer | 82.2 | 82.8 | 78.5 |

All correct configs are **bitwise identical** to the comfy-kitchen kernel on full
and partial tiles; integer reference (int64) passed.

## Shape-aware dispatch

| Shape | Config | Reason |
|---|---|---|
| N=24576, K=4096 | cfg3 XOR g16 | best/near-best for all M |
| N=4096, K=12288 | cfg3 | best |
| N=4096, K=4096 | cfg3 | best |
| partial M/N | cfg3 with bounds checks | bitwise vs baseline |
| unsupported | comfy-kitchen fallback | fail closed |

## Model integration

- gate_up 310.7→296.0 ms (−4.7%), down 129.7→123.0 ms (−5.0%), QKV+out 233.1→222.5 ms (−4.5%).
- Full 1024² DiT GEMM 673.4→642.4 ms; step 918→889 ms (GEMM-only).
- With Fused QKV: DiT 7.400→7.050 s (−4.73%), cached 918→873.5 ms, pixels identical.

## 2048²

GEMM 2641.5→2525.1 ms (−4.4%); DiT 41.393→40.634 s (−1.83%), below the 2% gate.
Attention (38.8%) dilutes the GEMM gain. Fused QKV+GEMM measured −1.9…−3.8% with
clock drift; NOT_ESTABLISHED.
