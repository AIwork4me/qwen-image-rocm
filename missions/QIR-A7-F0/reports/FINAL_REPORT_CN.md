# MISSION QIR-A7-F0 最终报告（Reports A–G 汇编）

生成：2026-12-12（数字全部来自 raw_results/*.jsonl，可逐值复算）
配套：statistics/TABLES.md（自动生成表）、delivery/（孟总交付包）

---

## Report A — 执行摘要

见 `delivery/EXECUTIVE_SUMMARY_CN.md`（7 问直答 + 已验证/预期区分）。

## Report B — 算子级竞争结果

对照基线 = R0（F0_PROXY_PUBLIC_SUBQUAD，非 F0）。完整表见 statistics/TABLES.md；
CSV 见 delivery/PERFORMANCE_COMPARISON.csv（含 F0 行 = BLOCKED_BY_ASSET_ACCESS）。

## Report C — 真实 DiT Block 竞争结果（block-0 真实权重重放）

完整表见 statistics/TABLES.md；attention share 与 Amdahl 上限见同文件。
Full DiT Step / 连续多 Block：BLOCKED_BY_HOST_HARDNESS（死亡域禁令）。

## Report D — 完整生图竞争结果

| Resolution | Steps | F0 s | A7 STRICT s | A7 PERF s | 最佳合格方案 | 耗时降低 | VRAM | Quality |
|---|---:|---|---|---|---|---|---|---|
| 1024×1024 | 25 | NOT_RUN | NOT_RUN | NOT_RUN | 未评定 | 未评定 | 未测 | 未测 |
| 1024×1024 | 40 | NOT_RUN | NOT_RUN | NOT_RUN | 未评定 | 未评定 | 未测 | 未测 |
| 1920×1088 | 25 | NOT_RUN | NOT_RUN | NOT_RUN | 未评定 | 未评定 | 未测 | 未测 |
| 1920×1088 | 40 | NOT_RUN | NOT_RUN | NOT_RUN | 未评定 | 未评定 | 未测 | 未测 |
| 1536×2048 | 25 | NOT_RUN | NOT_RUN | NOT_RUN | 未评定 | 未评定 | 未测 | 未测 |
| 1536×2048 | 40 | NOT_RUN | NOT_RUN | NOT_RUN | 未评定 | 未评定 | 未测 | 未测 |
| 2752×1536 | 25 | NOT_RUN | NOT_RUN | NOT_RUN | 未评定 | 未评定 | 未测 | 未测 |
| 2752×1536 | 40 | NOT_RUN | NOT_RUN | NOT_RUN | 未评定 | 未评定 | 未测 | 未测 |

**全部 24 个 E2E 单元 NOT_RUN**：双阻塞（① 本机死亡域：满驻留 bf16 DiT + VAE =
三连挂实证禁区；② F0 资产未获得）。无估算值填充。解除：孟总侧 N-E2E + N-F0。

## Report E — 24 小时生图产能

| 口径 | F0 | A7 STRICT | A7 PERF |
|---|---|---|---|
| 理论日产能（floor(86400/单张)） | NOT_RUN（无 E2E 实测） | NOT_RUN | NOT_RUN |
| 稳定性测试实际吞吐 | NOT_RUN（2h stress 禁止） | NOT_RUN | NOT_RUN |
| 实测 24h | NOT_RUN | NOT_RUN | NOT_RUN |

**不输出任何编造产能数字**。唯一量化锚（供产品机验证时对照）：块级 attention
share 与 Amdahl 上限（TABLES.md，DERIVED_NOT_MEASURED 标注）。

## Report F — 质量资格矩阵

见 `delivery/QUALITY_REPORT_CN.md`（含最坏样本与失败数=0 声明 + 未关闭项清单）。

## Report G — 最终产品建议

见 `reports/FINAL_VERDICT.md`（六选一结论=6 证据不足 + 研究资格子结论；
产品 allowlist 空；默认 F0 不变）。

---

## QAF00–QAF35 任务状态总表

见 `reports/TASK_LEDGER.json`（每任务 status + evidence 指针）。
