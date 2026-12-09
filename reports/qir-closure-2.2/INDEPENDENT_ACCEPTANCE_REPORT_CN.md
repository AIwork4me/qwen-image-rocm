# SC06 独立验收报告（自审 + 独立测试 Oracle）

## 1. 验收范围与诚实声明

本轮由同一实现 Agent 完成代码与验收脚本，因此**不是第三方独立审计**。验收
使用与实现分离的干净 Checkout、独立 CPU Oracle、失败注入和原始证据复算。记录：

`SELF_REVIEW_WITH_INDEPENDENT_TEST_ORACLES`

## 2. 干净环境

- 干净 Clone：`/tmp/opencode/accept`（由本地仓库 `dae1627` 克隆）
- 固定 Commit：`dae1627`（本轮代码/证据提交）
- 工作区状态：`git status --short` 为空
- 无开发缓存/旧实验数据参与测试
- 不访问私有 F0、不操作宿主 GPU Reset、不升级 ROCm

## 3. 执行结果

| 检查 | 结果 | 证据 |
|---|---|---|
| `ruff check .` | PASS | 干净 checkout |
| `pytest tests/` | 156 passed, 1 skipped | 干净 checkout |
| Delivery CPU suite | 23 passed, 5 skipped | `CUDA_VISIBLE_DEVICES=""` |
| Package integrity | PASS | `health_check --mode package` |
| Descriptor C++ host test | PASS | `Q30_DESCRIPTOR_HOST_TESTS_PASSED` |
| Descriptor mutations | 13/13 detected | `HARNESS_SAFETY_TEST_MATRIX.csv` |
| Evaluator mutations/faults | 15/15, 0 false EXACT | `EVALUATOR_MUTATION_RESULTS.json` |
| Safe runner failure injection | 8/8 detected | `BENCHMARK_FAILURE_INJECTION_MATRIX.csv` |
| CPU install/rollback | PASS | `INSTALL_ROLLBACK_REGRESSION_RESULTS.json` |
| GPU L2 small-safe TN/NN | PASS | `GPU_L2_SMALL_SAFE_RECEIPT.json` |
| GPU runtime health | PASS, actual GEMM dispatch verified | `RUNTIME_HEALTH_RECEIPT.json` |
| Research tag unchanged | PASS | `qir-linux-research-1.2` 未移动 |
| Product admission | NOT ESTABLISHED | `PRODUCT_GATE_VERDICT.json` |

## 4. 未执行的验收（不得声称 PASS）

- 新 GPU 安装→启用→回退实测（本轮只做 CPU 链接回归）；
- 修正版 Harness 的 L3 真实 Shape 资格（stock reference identity 未建立）；
- 修正版 Harness 的受控跨库 A/B、Fused QKV、Workspace Sweep；
- F0、XTX、Editing、OCR、Human Review、16h；
- 独立第三方审计。

## 5. 结论

CPU 工程收口与 L2 GPU 安全自检完成；GPU 重赛与产品资格明确待办。没有用绿色
CI 或 CPU mock 掩盖物理证据缺口。
