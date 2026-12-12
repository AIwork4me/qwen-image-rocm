# QAF29 — 最终竞争排名与裁决（QIR-A7-F0）

## 统计口径（QAF27，冻结）

Speedup = base/cand；Latency reduction = 1 − cand/base；吞吐提升 = base/cand − 1。
全部加速比的 base = **R0（F0_PROXY_PUBLIC_SUBQUAD）**——不是 F0。
几何均值仅汇总四个研究工作点，不声称等于孟总业务平均收益（无业务分辨率分布）。

## 各分辨率最快合格后端（研究资格，vs R0）

| 分辨率 | 最快（数值合格后端） | 算子级 STRICT [CI95] | 算子级 PERF [CI95] | 块级 STRICT [CI95] | 块级 PERF [CI95] | 不推荐 | 原因 |
|---|---|---|---|---|---|---|---|
| 1024×1024 | A7 PERF | 2.141 [2.132,2.153] | 2.335 [2.327,2.342] | 1.206 [1.204,1.208] | 1.220 [1.218,1.221] | A7 v1 | v1 短板在长序列（见下行） |
| 1920×1088 | A7 PERF | 2.047 [2.030,2.067] | 2.231 [2.193,2.273] | 1.303 [1.302,1.303] | 1.338 [1.337,1.339] | A7 v1 | 同上 |
| 1536×2048 | A7 PERF | 1.991 [1.943,2.033] | 2.157 [2.027,2.307] | 1.425 [1.424,1.427] | 1.470 [1.467,1.472] | A7 v1 | 同上 |
| 2752×1536 | A7 PERF | 2.127 [2.097,2.157] | 2.450 [2.374,2.510] | 1.578 [1.576,1.580] | 1.663 [1.659,1.667] | A7 v1 | v1 237ms 慢于 R0 188ms（掩码开销） |

几何均值（5 进程配对 bootstrap）：算子级 STRICT 2.076×、PERF 2.291×、v1 1.397×；
**块级（真实 block-0 权重）STRICT 1.371×、PERF 1.413×**；attn share（R0 块内实测）
0.519/0.619/0.694/0.756 随分辨率递增；Amdahl 自洽（BDU 理论 1.205 vs 实测 1.206）。

（PERF 与 STRICT 数值均过 fp32 参考门禁；PERF 快于 STRICT；若按"逐位无损"口径则
合格者仅 STRICT——相对 A7 v1 逐位，不相对 F0。）

## 任务书六选一结论

**结论 6：证据不足，不能决定 A7 vs F0**——但附加强证据子结论：
- 6a. 在公开基线（R0）对照下，A7 STRICT/PERF 四工作点全部获胜（CI95 下界 >1，
  预注册获胜规则满足）——**研究资格成立**（WSL2 级）；
- 6b. A7 v1（历史对照）在 RLG 大序列不敌 R0（长序列掩码开销）——历史内核不应回退采用；
- 6c. F0 对照、E2E、图像质量、产品稳定性四类门禁 OPEN → 产品准入最高 Tier B。

## 产品准入门禁应用（QAF28）

| Candidate | E2E Speedup | Quality | VRAM | Stability | Native Linux | Recommendation |
|---|---|---|---|---|---|---|
| F0 | Baseline | n/a | n/a | n/a | n/a | 维持（默认，未受挑战） |
| A7 STRICT | NOT_RUN | 算子级 PASS / 图像级 NOT_RUN | 未测（kernel 域无增长，见 soak） | kernel 级 PASS / 产品级 NOT_RUN | PENDING | Tier B：研究候选，待 F0 对照+Native Linux |
| A7 PERF | NOT_RUN | 同上（位差 0.34-0.79% 已归因） | 同上 | 同上 | PENDING | Tier B：研究候选（性能最优） |
| Hybrid Dispatch | NOT_RUN | — | — | — | — | 设计已备（DISPATCH_POLICY），allowlist 空 |

- 无任何配置获 Tier S/Tier A（规则性：F0 臂 OPEN，非实验失败）。
- 无 REJECTED 项：无数学语义错误、无质量退化证据、无隐式降精度、无伪造基线、可复现、无稳定性事故。

## 显存回归

算子/块级域无显存回归（soak VRAM 增长见 stability；产品级 VRAM 未测——E2E 阻塞，
如实标注）。256MiB 回归门禁在产品机 E2E 时检验。
