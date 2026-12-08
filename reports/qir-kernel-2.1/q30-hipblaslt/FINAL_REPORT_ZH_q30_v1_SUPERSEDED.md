> **SUPERSEDED — 保留作审计记录。** 本文的 NN “36% faster” 结论和 rocBLAS “EXACT” 计时臂已被 `Q30_RETRACTION_NOTICE.md` 撤回。请以 `FINAL_REPORT_ZH.md` 为准。

# Q30 — hipBLASLt 质量约束 GEMM 与 Layout 资格报告

**一句话回答：本轮没有发现比 QIR2.1 EXACT rocBLAS/Tensile 更快且数值完全一致的 hipBLASLt 实现。15 个真实 BF16 TN Shape 的全部受测 hipBLASLt 候选（每 Shape 最多 128 个）均未通过 raw-byte EXACT 门禁；预转置 NN Layout 在 4096³ 上约快 36%（1.685 ms vs 2.645 ms TN stock），但输出与 TN Reference 不是 bitwise，因此不可准入。QIR2.1 EXACT 表保持不变。**

## A. Backend competition summary

Source RCA（`LT_BACKEND_SOURCE_RCA.md`）确认：

- rocBLAS 负数 solution index = **Tensile**（`-(idx+1)-10`）；
- 正数 index = **hipBLASLt**（`idx+1`）；
- gfx1100 不在 `isDefaultHipBLASLtArch()` 中；默认 rocBLAS 走 Tensile。

因此 QIR2.1 的 `-1140856068/-1140856061` 是 Tensile，Q30 的 hipBLASLt 对比是真正的跨库竞争。

| 项目 | 结果 |
|---|---|
| 真实 TN Shape 覆盖 | 15/15（另 3 个 real-activation 复验） |
| 每 Shape 枚举候选上限 | 128（ALL-compatible + heuristic 去重） |
| 实际执行候选 | 最大 128；部分 Shape 受支持性筛选后较少 |
| hipBLASLt EXACT survivors | **0** |
| rocBLAS stock reference bitwise | 全部 true（参考有效） |
| QIR2.1 Tensile EXACT | 保持唯一通过 EXACT 的路径 |
| Extended 16384 tokens | 3 个 Shape，TN 枚举 128，0 个 EXACT |

## B. Algorithm search coverage

原始逐 Shape 记录：`bench/results/qir-kernel-2.1/q30-hipblaslt/CROSS_LIBRARY_RAW_TIMINGS.jsonl`。
`LT_ALGORITHM_SEARCH_SUMMARY.csv` 记录每个 Shape 的 `all_count`、`heuristic_count`、
执行数、EXACT 数、最佳 kernel、workspace。搜索是
`ALL_COMPATIBLE_PLUS_HEURISTIC_CAPPED_128`，不是无穷穷举；未测试到的候选如实标记为
cap/not-run，不宣称 Exhaustive。

## C. Weight layout (TN/NN)

| 项目 | 结果 |
|---|---|
| TN stock 4096³ | 2.6446 ms |
| 预转置 NN stock 4096³ | **1.6852 ms**（约 1.57×） |
| NN bitwise vs TN reference | **False** |
| NN hipBLASLt EXACT survivors | 0 |
| 结论 | NN 更快但破坏原始 BF16 位语义，`NOT_ADMITTED_EXACT` |

NN 的预转换是纯 BF16 bit copy（`W.t().contiguous()`），没有重新量化；慢/快差异来自
不同 layout 的 reduction order。预转换显存成本约为原 Weight 一份（+14 GiB 全模型）；
24GB XTX 不能简单 duplicate，需要安全的 replace/CPU canonical 生命周期，未在 Q30 内完成。

## D. BF16 Fused QKV

`BF16_FUSED_QKV_RESULTS.json` 未生成：枚举/benchmark 超出本轮 GPU 时间盒，
状态为 `NOT_RUN_TIMEBOX`。不宣称任何 QKV 融合收益；原始 Q/K/V 三个 EXACT GEMM 仍是
唯一已验收路径。源码审计确认 Qwen-Image 2.1 的 Q/K/V Linear 均 `bias=False`，输入相同，
数学上可融合；但融合后的 N=12288 是新的 GEMM Shape，必须重新做 EXACT 选型，不能沿用
三个 N=4096 的结果。

## E. Epilogue

模型源码中 Attention/MLP Linear 均 `bias=False`；没有真实的 GEMM+Bias 可融合机会。
LT05 结论：`NO_OPPORTUNITY`。未开展无模型价值的 Epilogue 研究。

## F. Full-model performance

由于没有任何 hipBLASLt/NN/Fused 候选通过 EXACT 门禁，**没有**执行 Q30 的完整 DiT
A/B/C/D；不把微基准结果冒充完整 DiT 收益。QIR2.1 的完整 DiT/VAE/像素结果仍然有效。

## G. GPU Kernel RCA

- hipBLASLt TN kernel 使用与 Tensile 不同的 reduction order；在真实 BF16 输出上不是
  raw-byte 一致。因此“更快”没有产品意义（违反 EXACT 契约）。
- gfx1100 默认走 Tensile；hipBLASLt 需要显式环境/正数 index 才启用。
- NN 的更快结果说明 layout-specific kernel 有性能机会，但当前版本没有同时满足
  EXACT 的 NN 候选；这是一个明确的跨库选择缺口，可作为上游研究材料。

## H. Product value

- **不更新** QIR2.1 EXACT Solution Table；
- 不新增 Weight Layout Adapter；
- 客户仍无需 Autotune；
- 不增加产品集成复杂度；
- 保持 QIR2.1 的 Guard / 专用 Worker / 回退门禁；
- XTX 仍需独立重新验核。

## I. AMD ROCm upstream value

可复现材料：`bench/qir_kernel_21/q30/`（C++ harness、枚举、数值/性能记录、布局）、
`LT_REAL_SHAPE_INVENTORY.csv`、`CROSS_LIBRARY_RAW_TIMINGS.jsonl`。建议 AMD 关注：

1. gfx1100 上 hipBLASLt TN 与 rocBLAS/Tensile 的 BF16 reduction/bitwise 差异；
2. NN layout 的性能机会与精度代价；
3. 将真实 workload 的 cross-library selection 纳入 heuristic 评估。

未授权、未提交第三方 Issue/PR。

## J. Verdict

`RESEARCH_COMPLETE_WITH_NEGATIVE_RESULTS`。QIR2.1 交付不变。
