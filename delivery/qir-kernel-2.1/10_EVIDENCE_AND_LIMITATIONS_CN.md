# 证据范围、撤回结论与限制（孟总技术团队必读）

本文件把“能信什么、不能信什么、还缺什么”集中在一页。科研细节通过链接追溯。

## 1. 已验证范围（W7900 48GB 参考）

| 资产 | 证据 | 当前声明 |
|---|---|---|
| 15 个 BF16 GEMM Shape 数值一致 | `evidence/OPERATOR_VERIFY.json`、`evidence/provenance/` | 已测输入 raw-byte bitwise；不等于全局最优 |
| EXACT Solution Table 性能收益 | `evidence/` 历史 microbench | 已测 Shape 有性能收益；W7900 冻结栈 |
| 单帧 Conv2D VAE | `evidence/VAE_FLOAT_OUTPUT_COMPARISON.jsonl` | float/RGBA/alpha bitwise；T=1 特化 |
| 组合像素/latent | `evidence/COMPOSITION_NUMERICAL_SCOREBOARD.csv` | 8 个配置历史 exact |
| Runtime Guard/回退 | `evidence/RUNTIME_GUARD_REPORT.md`、`ROLLBACK_TEST_RESULTS.json` | 专用 Worker 下可回退；需要重启 |
| 安装/回退 CPU 回归 | `reports/qir-closure-2.2/INSTALL_ROLLBACK_REGRESSION_RESULTS.json` | 本轮 CPU 安装/重复安装/回退/用户文件保留 |

## 2. 已撤回（不得再引用为有效结论）

| 旧结论 | 撤回原因 | 替代状态 |
|---|---|---|
| `NN_FASTER_BUT_NOT_BITWISE` / `1.569×` | 旧 NN descriptor 用 `opB=T`，不是 `W(N,K)·X(M,K)^T` | `RETRACTED` |
| NN stock `1.68517ms` 是 GEMM | 同上，错误乘积 | `RETRACTED` |
| 旧 rocBLAS “EXACT” Timing Arm | 用 `algo_standard`，solution index 被忽略 | `RETRACTED` |
| 旧跨库 hipBLASLt/rocBLAS 排名 | 旧 harness 未运行有效候选 | `RETRACTED` |
| “Q30 完整负结果已完成” | 只有 retrospective TN 筛查；修正版真实 Shape 未完成 | `PARTIAL_WITH_DECLARED_LIMITATIONS` |
| “所有分辨率交互 <0.25s” | 仅 4/8 配置；2048² 交互 −39.0s | 逐配置状态 |
| 2048²/24 = 14.398% 产品收益 | A 有 323.2156/319.8335 两值；顺序/allocator 混杂；2.507% 是 B+C−D 估计 | `NOT_ESTABLISHED_CONTROLLED_REMEASUREMENT_REQUIRED` |

完整机器可读：`reports/qir-closure-2.2/CLAIM_RETRACTION_REGISTRY.jsonl`、
`reports/qir-closure-2.2/EVIDENCE_STATUS_MATRIX.csv`。历史原始数据未删除。

## 3. Solution Table 的正确表述

**可以说：** “15 个已测真实 BF16 GEMM Shape 的、经过数值验证且具有性能收益的
Solution Table。”

**不可以说：** “15 个 Shape 已穷举所有候选算法，证明全部是全局最快 EXACT。”

原因（由原始账本复算）：

- 6/15 有逐 Shape 候选枚举，每个 160 个 rocBLAS 候选、74 个 EXACT；
- 3/15 交付 ID 与同一账本最快 EXACT 不同（差异多在 3% 内，跨 run 重排）；
- 9/15 没有逐 Shape 枚举，只有 15-shape exact/stock microbench；
- 候选空间不是穷举，Workspace/算法枚举范围有限。

逐 Shape 证据：`reports/qir-closure-2.2/EXACT_SOLUTION_PROVENANCE_MATRIX.csv`。

## 3.1 硬件身份口径

W7900 物理为 96 Compute Units / 48 Workgroup Processors；PyTorch
`multi_processor_count` 在 gfx1100 上返回 48（WGP 口径）。两个数字不矛盾，但
报告时必须写清字段。当前环境实测：rocminfo 96 CU、PyTorch 48。证据：
`reports/qir-closure-2.2/HARDWARE_IDENTITY_RECONCILIATION.json`。

## 4. Q30 修正版工具状态

- 强制 Preflight、Canonical Descriptor、Checked Size Accounting、fail-closed
  Comparator、Repeatability Buffer 修复已完成。
- CPU mutation/fault-injection 测试通过；C++ host descriptor 测试通过。
- 真实 GPU：L2 小尺寸合法 TN/NN `128x256x64` 与 `17x13x11` layout check 通过。
- 4096³ 诊断 smoke 可执行，但 ad-hoc `torch.mm` 参考与 C++ stock rocBLAS default
  不 bitwise；因此 **不构成 L3 真实 Shape 物理资格**。真实 Shape 的 Stock
  Reference Identity 与完整重赛见 `reports/qir-closure-2.2/GPU_REQUALIFICATION_BACKLOG.md`。

## 5. 未完成的产品资格

`F0_PRODUCT_BASELINE_PENDING`、`TARGET_HARDWARE_PENDING`、
`INTEGRATION_NOT_PHYSICALLY_VERIFIED`、`OCR_NOT_RUN`、`HUMAN_REVIEW_PENDING`、
`PRODUCT_LONG_WINDOW_PENDING`。因此：

**`PRODUCT_ADMISSION_NOT_ESTABLISHED`，生产默认未改变。**

## 6. 追溯入口

- 证据冻结：`reports/qir-closure-2.2/HISTORICAL_EVIDENCE_MANIFEST.json`
- 纠错报告：`reports/qir-closure-2.2/SCIENTIFIC_CORRECTION_REPORT_CN.md`
- Harness：`reports/qir-closure-2.2/HARNESS_SAFETY_REPORT.md`
- 评测器：`reports/qir-closure-2.2/NUMERICAL_EVALUATOR_REPORT.md`
- 最终结论：`reports/qir-closure-2.2/FINAL_VERDICT.json`
