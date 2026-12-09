# QIR-CLOSURE-2.2 最终报告（项目所有者）

**QIR-CLOSURE-2.2 已完成 CPU 工程收口与 L2 小尺寸真实 GPU 安全自检；孟总现在可以更稳定、高效、可信地集成 W7900 参考成果。仍需真实硬件/产品验收的是：F0、RX 7900 XTX 24GB、修正版 Harness 的 L3 真实 Shape 重赛、2048²/24 受控复测、BF16 24GB 高分辨率、Editing/OCR/Human Review/16h。产品准入仍为 `PRODUCT_ADMISSION_NOT_ESTABLISHED`。**

## A. Work Package Completion

| WP | Status | Actual Changes | Test Evidence | Remaining Limits |
|---|---|---|---|---|
| SC00 证据纠错 | PASS_WITH_LIMITATIONS | 冻结 29 项证据；18 条 Claim；撤回旧 NN/EXACT 臂/跨库排名；Q30 状态修正 | `HISTORICAL_EVIDENCE_MANIFEST.json`、`CLAIM_RETRACTION_REGISTRY.jsonl` | 历史正确性仍是“已测输入”范围 |
| SC01 Harness 安全 | PASS_CPU + L2 | 强制 Preflight、统一 Descriptor、Checked Size、CPU Oracle、mutation tests、L2 TN/NN | `HARNESS_SAFETY_TEST_MATRIX.csv`、GPU L2 receipt | L3 真实 Shape stock reference identity 待建立 |
| SC02 评测器 | PASS_CPU + L2 | `gpu_compare` fail-closed；Repeatability 双 Buffer 修复；CPU comparator/fault injection | 15/15 mutation，0 false EXACT；L2 repeat PASS | GPU comparator fault injection 未做 |
| SC03 Benchmark | PASS_CPU + L2 | 算法身份/失败样本/计时边界/枚举去重；Safe Runner；Legacy 隔离 | failure injection 8/8；runner/hash/atomic | 修正版真实 Shape 基准未跑 |
| SC04 溯源 | PASS_WITH_LIMITATIONS | 15 条逐 Shape 证据；组合复算；硬件 96 CU/48 WGP/48 runtime；文档一致性 | 3/3/9 分类；`RECOMPUTED_COMPOSITION_SCOREBOARD.csv` | 9 个 Shape 无枚举；3 个 ID 与账本最快不同 |
| SC05 技术转移 | PASS_CPU + Runtime Health | 交付文档重构；2.0 迁移 guard；Health 四模式；安装/回退 CPU 回归；Manifest | package PASS；install/rollback PASS；runtime health PASS | 新 GPU 安装/回退未重跑 |
| SC06 验收/GitHub | PASS_SELF_REVIEW | 干净 checkout；PR #17 合并；exact-head/post-merge CI 成功 | 见下 H 节 | 非第三方独立审计 |

## B. Scientific Correction

- **撤回**：旧 NN `1.569×` / `1.68517ms`（`opB=T` 错误乘积）；旧 rocBLAS “EXACT”
  Timing Arm（`algo_standard` 忽略 solution index）；由此推导的跨库排名与
  Break-even；旧 “所有分辨率交互 <0.25s”。
- **保留**：QIR2.0/QIR2.1 的 15-shape bitwise 正确性、性能 microbench、VAE
  float/RGBA、8 配置像素/latent exact、Guard/回退证据。
- **影响 QIR2.1 吗**：不影响 EXACT Table、Runtime 计算路径和生产默认；只是把
  “最优性”降级为有界证据，并修正 Q30 结论。
- **仍然有效**：15 个已测 Shape 的数值一致性与性能收益；VAE 特化；W7900
  参考路径；但都不是全局最优或 F0 收益。

## C. Benchmark Harness Safety

- 所有正常 GPU 入口强制 Preflight；失败不建 Stream/Buffer、不加载算法、返回 3。
- Canonical Descriptor 是 API 参数的唯一来源；TN/NN、lda/ldb/ldc、文件精确长度、
  workspace、整数溢出、访问范围全部检查。
- 旧危险 Descriptor 仅做 CPU 拒绝测试，不向 GPU 提交。
- Safe Runner 自动 preflight、校验输入/参考 Hash、检查退出码、Schema、原子写、
  超时、断点/Experiment ID；Legacy 二进制已去除执行位并隔离。
- CPU/真实结果：13/13 descriptor/file mutations、8/8 runner failure injections；
  L2 TN/NN `128x256x64`、`17x13x11` 真实 GPU PASS。
- 4096³ 诊断：可执行，但 ad-hoc `torch.mm` 参考与 C++ stock rocBLAS default
  不 bitwise（39929/16777216, max_abs 0.5），**不记为 L3 PASS**。

## D. Evaluator Trust

- `gpu_compare` 现在检查 malloc/memset/launch/sync/readback；失败返回
  `COMPARISON_EXECUTION_FAILED`，绝不返回 `diffs=0` 当 EXACT。
- hipBLASLt Repeatability 使用第二个 Gemm 绑定 `dD2`，两次真实输出比较；L2
  TN/NN 均 `repeat_equal=true`。
- 独立 CPU raw-byte comparator：15/15 预期结果，fault injection 6 类全部失败
  关闭，false EXACT = 0。
- 单字节篡改 ref 的 L2 测试：`diffs=1`，无候选被判定 EXACT。
- 边界：GPU fault injection 与全设备内存安全仍需后续物理验收。

## E. Scientific Provenance

- 15/15 逐 Shape 绑定了原始账本/microbench/Operator 收据与 SHA256。
- **3 个**：交付 ID = 同账本最快 EXACT（有界 160 候选）。
- **3 个**：交付 ID 与账本最快不同（4096³、24576×4096×4096、24576×16512×4096），
  差异多在 3% 内，缺受控 A/B。
- **9 个**：无逐 Shape 候选枚举，只有 15-shape microbench。
- 正确性：历史 W7900 已测输入 bitwise PASS。性能：历史 microbench 有收益。
  **最优性：NOT_ESTABLISHED。**
- 组合交互：仅 4/8 配置在 0.25s 内；2048²/24 观测 14.398% 有顺序/allocator
  混杂，2.507% 是 B+C−D 估计，状态 `NOT_ESTABLISHED_CONTROLLED_REMEASUREMENT_REQUIRED`。

## F. Technology Transfer

- 唯一入口 `delivery/qir-kernel-2.1/`；历史 2.0 仅追溯。
- 安装默认 OFF；检测 2.0 旧节点默认拒绝；升级备份受管文件，不删用户文件/
  缓存/其它节点；回退需重启 Worker。
- Health Check 分 `package/preflight/runtime/physical`，各自成功条件与退出码；
  `product_qualified` 恒 false。
- CPU 安装/回退/幂等/冲突/用户文件保护 PASS；真实 W7900 `runtime` health PASS
  且 actual GEMM dispatch verified。
- Manifest 101 个受管文件，包完整性 PASS。

## G. Engineering Change Impact

| 变更类别 | 内容 | 是否影响 GPU 计算路径 | 是否需重新物理验收 |
|---|---|---|---|
| 文档 | 交付/科研报告、撤回/限制、迁移指南 | 否 | 否 |
| 测试 | CPU descriptor/comparator/runner/install 测试 | 否 | 否 |
| 科研 Harness | `cross_library.cpp`、descriptor、safe runner | 仅科研入口，不在生产 Runtime | 是；L2 已过，L3 待做 |
| 生产 Runtime | 未改 `gemm_dispatch`/`vae_dispatch`/guards | 否 | 否（历史 GPU PASS 保留） |
| Solution Table | 未改 CSV/ID/时间 | 否 | 否 |

## H. GitHub

| PR | HEAD | CI | Merge Status |
|---|---|---|---|
| #17 | `9b5e720` | [run 48204253842](https://github.com/AIwork4me/qwen-image-rocm/actions/runs/48204253842) SUCCESS | MERGED |

- 合并 Commit：`cbc591d259cb26e63fc41226041280bf5db6af40`
- 合并后 main CI：[run 48204365220](https://github.com/AIwork4me/qwen-image-rocm/actions/runs/48204365220) SUCCESS
- Research Tag：`qir-linux-research-1.2` 未移动，仍指向 `858308cf...`
- Delivery Path：`delivery/qir-kernel-2.1/`
- Manifest SHA256：`cf38cd06e280e226edd2293ce7b12b84c09a6c51b5c07a5eccc3f5419c00ae2c`
- 收尾收据 Commit 会在本报告合并后更新；`FINAL_VERDICT.json` 记录合并 Commit 与 CI。

## I. Remaining Product Gates

| Gate | Status |
|---|---|
| 真实 F0 | `F0_PRODUCT_BASELINE_PENDING` |
| RX 7900 XTX 24GB | `TARGET_HARDWARE_PENDING` |
| 2048²/24 受控性能 | `NOT_ESTABLISHED_CONTROLLED_REMEASUREMENT_REQUIRED` |
| BF16 24GB 高分辨率显存 | `NOT_ESTABLISHED` |
| Native Editing / 三参考图 | `INTEGRATION_NOT_PHYSICALLY_VERIFIED` |
| OCR | `NOT_RUN` |
| Human Review | `HUMAN_REVIEW_PENDING` |
| 16h 长窗 | `PRODUCT_LONG_WINDOW_PENDING` |
| 修正版 Harness L3/L4 | `PENDING` (`GPU_REQUALIFICATION_BACKLOG.md`) |

## J. Handoff Links

- 孟总技术交付说明：`delivery/qir-kernel-2.1/TECHNOLOGY_TRANSFER_ACCEPTANCE_CN.md`
- 唯一入口：`delivery/qir-kernel-2.1/00_README_CN.md`
- Quickstart：`delivery/qir-kernel-2.1/02_QUICKSTART_CN.md`
- 生产集成：`delivery/qir-kernel-2.1/03_PRODUCTION_INTEGRATION_CN.md`
- 目标硬件验收：`delivery/qir-kernel-2.1/08_RX7900XTX_QUALIFICATION_CN.md`
- 证据与限制：`delivery/qir-kernel-2.1/10_EVIDENCE_AND_LIMITATIONS_CN.md`
- 证据矩阵：`reports/qir-closure-2.2/EXACT_SOLUTION_PROVENANCE_MATRIX.csv`
- 最终报告：`reports/qir-closure-2.2/FINAL_REPORT_ZH.md`
- 最终裁决：`reports/qir-closure-2.2/FINAL_VERDICT.json`
- PR #17：https://github.com/AIwork4me/qwen-image-rocm/pull/17
- Exact-head CI：https://github.com/AIwork4me/qwen-image-rocm/actions/runs/48204253842
- Post-merge CI：https://github.com/AIwork4me/qwen-image-rocm/actions/runs/48204365220
