# MISSION QIR-A7-F0 — 任务索引

任务书：A7 Triton FlashAttention vs F0（孟总产品基线）正面竞争验证。
全文见会话任务书（QAF00-QAF35，10 Phases，Reports A-G）。

## 本目录结构

```
missions/QIR-A7-F0/
  MISSION.md                 <- 本文件
  EXPERIMENT_PROTOCOL.md     <- 预注册协议（门禁先冻结）
  ACCEPTANCE_GATES.json      <- v1 冻结 + v2 修订（mismatch 门禁单位校准错误，全程留痕）
  manifests/                 <- QAF02 六件套（环境/软件/模型/基线/GIT/GPU健康）
  baselines/                 <- QAF03-05 F0 验证与 dispatch 裁决
  workload_corpus/           <- QAF06-08 语料冻结
  benchmarks/                <- 全部脚本（operator/block/soak/repro/regression/stats/report/sync）
  raw_results/               <- WSL 证据镜像 + SHA256SUMS
  statistics/                <- QAF_STATS.json + TABLES.md（自动生成）
  quality/                   <- QAF16-23 E2E/质量门禁裁决
  stability/                 <- QAF30 soak 分析
  reproduction/              <- QAF31 复现 + mutation tests（10/10）
  reports/                   <- 任务账本、公平性归因、Native Linux 边界、最终裁决、最终报告
  delivery/                  <- QAF34 孟总交付包（README/EXEC/CSV/QUALITY/SHAPES/DISPATCH/linux_qual/rollback）
```

## 实验段（沿用 QIR-BF16-1.2 账本序号）

| 段 | 内容 | 状态 |
|---|---|---|
| E0022 | pilot：语料冻结 + 全数值 + dispatch 证据 + 冷 JIT + 探针性能 | PASS |
| E0023-E0027 | 算子级 5 独立进程正式统计 | PASS（STRICT 1.99-2.14x geo 2.08x） |
| E0028-E0032 | 真实 block-0 块级 5 进程 | PASS（STRICT geo 1.371x / PERF 1.413x） |
| E0033 | kernel 级 soak（QAF30 替代） | CANCELLED（安全决定，见 stability/） |
| E0034 | 独立复现（corpus hash + 1-ULP 门禁 v2 + 性能点） | PASS（hash 匹配、1-ULP 4.8e-5、结论保持） |
| E0035 | 回归探针（短序列/guard/极端值/尾块） | PASS（0 失败；短序列无退化 1.6-2.45x） |
| E0036 | E0032 瞬态故障诊断（BDU 逐步复现） | PASS（DIAG_ALL_OK） |

注：E0023-E0027 首次执行遇 CRLF 脚本 bug（rc=2，账本留痕），修复后重跑；
E0022 前两次尝试为 torch 导入缺失与 run_a7 view bug（账本留痕）；
E0028-E0031 首轮 modnorm 广播 bug + E0032 瞬态 aperture violation
（诊断定性 TRANSIENT_DEVICE_FAULT，见 reports/INCIDENT_E0032.md）。
全部失败记录保留，未删除（AQ01 纪律）。
