# QAF 统计汇总（自动生成，逐值可溯 raw_results/*.jsonl）

## Report B — 算子级（operator latency，产品布局进出，5 进程 x 30 iter，配对 bootstrap CI95）
| Resolution | Q x KV | R0 ms | A7v1 ms | STRICT ms | PERF ms | STRICT/R0 [CI95] | PERF/R0 [CI95] | n |
|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 4096x4340 | 10.57 | 5.92 | 4.94 | 4.53 | 2.141 [2.132,2.153] | 2.335 [2.327,2.342] | 5 |
| 1920x1088 | 8160x9001 | 40.17 | 25.01 | 19.62 | 18.00 | 2.047 [2.030,2.067] | 2.231 [2.193,2.273] | 5 |
| 1536x2048* | 12288x12537 | 94.72 | 56.39 | 47.57 | 43.90 | 1.991 [1.943,2.033] | 2.157 [2.027,2.307] | 5 |
| 2752x1536 | 16512x18428 | 187.59 | 237.03 | 88.21 | 76.56 | 2.127 [2.097,2.157] | 2.450 [2.374,2.510] | 5 |

## Report C — 真实 block-0 块级（5 进程 x 30 iter）
| Resolution | R0 ms | STRICT ms | PERF ms | STRICT/R0 [CI95] | PERF/R0 [CI95] | attn share(R0) |
|---|---|---|---|---|---|---|
| 1024x1024 | 35.83 | 29.71 | 29.38 | 1.206 [1.204,1.208] | 1.220 [1.218,1.221] | 0.519 |
| 1920x1088 | 88.51 | 67.94 | 66.16 | 1.303 [1.302,1.303] | 1.338 [1.337,1.339] | 0.619 |
| 1536x2048* | 164.96 | 115.72 | 112.24 | 1.425 [1.424,1.427] | 1.470 [1.467,1.472] | 0.694 |
| 2752x1536 | 280.89 | 177.96 | 168.88 | 1.578 [1.576,1.580] | 1.663 [1.659,1.667] | 0.756 |

几何均值：{"operator:a7_v1_T0": 1.3973, "operator:a7_strict_T4": 2.0756, "operator:a7_perf_T7": 2.2908, "block:strict": 1.3711, "block:perf": 1.4132}

## Amdahl（块内实测）
{
 "BDU1024": {
  "attn_share_r0": 0.5187,
  "attn_subgraph_speedup": 2.8674,
  "block_bound_theoretical": 1.5101,
  "block_measured": 1.2058,
  "note": "approximate partition (subgraph excludes first modnorm); full-DiT-step/E2E NOT measured on this host (death domain)"
 },
 "UPL1920": {
  "attn_share_r0": 0.6194,
  "attn_subgraph_speedup": 2.5879,
  "block_bound_theoretical": 1.6131,
  "block_measured": 1.3027,
  "note": "approximate partition (subgraph excludes first modnorm); full-DiT-step/E2E NOT measured on this host (death domain)"
 },
 "BDAportrait": {
  "attn_share_r0": 0.6945,
  "attn_subgraph_speedup": 2.5339,
  "block_bound_theoretical": 1.7253,
  "block_measured": 1.4255,
  "note": "approximate partition (subgraph excludes first modnorm); full-DiT-step/E2E NOT measured on this host (death domain)"
 },
 "RLG2752": {
  "attn_share_r0": 0.7562,
  "attn_subgraph_speedup": 2.5725,
  "block_bound_theoretical": 1.8597,
  "block_measured": 1.5784,
  "note": "approximate partition (subgraph excludes first modnorm); full-DiT-step/E2E NOT measured on this host (death domain)"
 }
}

## 全部加速比均为 vs R0 公开代理（NOT F0）；F0 对照 BLOCKED_BY_ASSET_ACCESS；E2E BLOCKED_BY_HOST_HARDNESS
