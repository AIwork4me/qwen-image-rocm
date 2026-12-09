# SC05 集成 UX 验收报告（产品工程师视角）

## 1. 验收方式

从仓库干净 Checkout 的 `delivery/qir-kernel-2.1/` 开始，按 `00_README_CN.md`
和 `02_QUICKSTART_CN.md` 执行。验收分成：

- Documentation Walkthrough：阅读路径；
- CPU Integration：package/install/off/rollback；
- GPU Runtime：preflight/runtime/physical（本机 W7900 真实执行）；
- Mock Runtime：safe runner 失败注入；
- Historical GPU Receipt：历史安装/启用/回退收据；
- New Physical Qualification：仅 L2 小尺寸 harness 自检，不是产品资格。

## 2. 步骤与结果

| 步骤 | 命令/入口 | 结果 | 证据 |
|---|---|---|---|
| 阅读唯一入口 | `00_README_CN.md` | PASS | 文档 |
| 适用环境 | W7900 48GB / gfx1100 / ROCm 7.2.4 | 清楚 | README/TT 验收 |
| 前置条件 | ComfyUI Python、Linux、专用 Worker | 清楚 | 02/03 |
| 包完整性 | `health_check --mode package` | PASS | 安装回归 |
| CPU 安装 | `install.sh --cpu-only` | PASS | INSTALL_ROLLBACK |
| 安装后默认 OFF | `health_check --mode off` | PASS | 安装回归 |
| 理解显式启用 | `QIR21_EXACT_GEMM=on` / `QIR21_VAE_CONV2D=on` | 清楚 | 02/03 |
| Dedicated Worker | 文档明确重启/隔离要求 | PASS | 03/09 |
| 环境 Preflight | `--mode preflight` | GPU 本机可执行 | health receipt |
| Runtime 自检 | `--mode runtime` | GPU 本机可执行 | health receipt |
| Physical 自检 | `--mode physical` | 需要 ComfyUI 可导入；算子级 | 02/03 |
| 确认实际命中 | health 的 `actual_gemm_dispatch_verified` | 明确字段 | health schema |
| 性能复验 | `benchmark_abcd.sh` / provenance | 路径存在 | 02 |
| 异常回退 | `rollback.sh` + 重启 Worker | PASS（CPU 链接回归） | 09 |
| 2.0→2.1 迁移 | `LEGACY_VERSION_MIGRATION_GUIDE_CN.md` | 安装默认拒绝旧节点 | 回归 |

## 3. 发现的问题（已修复）

1. `install.sh` 在干净文件系统上因 `cp -a` 权限保留失败。
2. 安装目录缺少 Manifest 与 patches，导致 package 检查失败。
3. 2.0 旧节点没有安装前检测。
4. Health Check 未区分包/环境/运行时/物理模式。
5. 01/04 文档仍含旧“全部交互 <0.25s”和旧 Q30 NN 表述。

## 4. 未完成（不得声称）

- 真实 F0 集成：`F0_PRODUCT_BASELINE_PENDING`；
- XTX 24GB 真机：`TARGET_HARDWARE_PENDING`；
- 新的 GPU 安装→启用→回退实测：本轮只做 CPU 链接回归；
- OCR/Human Review/16h/编辑工作流：未完成。

## 5. 结论

对新接触 QIR 的工程师，唯一入口、命令、默认 OFF、Worker 隔离、异常回退和
限制说明已可执行、可追溯。产品准入仍需真实 F0/XTX/长窗/人工验收。
