# QIR-RADIANCE-1.0 交付包

面向孟总与 Linux AI 图像生成产品团队
日期：2026-12-11
验证平台：WSL2 Ubuntu 24.04 + AMD Radeon RX 7900 XTX（gfx1100）+ ROCm 7.2.4 + ROCDXG

---

## 这是什么

本交付包是 **MISSION QIR-RADIANCE-1.0** 的工程交付物，包含：

- 真实环境与 GPU 物理准入证据（R00）；
- Radiance 2.9.0 上游/分支比较与 Qwen-Image 2.1 算子覆盖复审（R01）；
- gfx1100 可复现构建、IQ8R 模型冻结（R02）；
- 引擎级 GPU 执行尝试与根因（R03）；
- `attn_prefix_self` 注册缺口的最小补丁（R04）；
- 性能/ComfyUI A/B/品质阶段的 NOT_RUN 说明（R05–R07）；
- 技术迁移矩阵（R08）；
- 一键复现脚本、manifest、证据索引与原生 Linux 验证指南（R09）。

## 最重要的结论（先看这里）

1. **GPU 本身没问题**：R00 全部通过；gfx1100 被真实识别；HIP kernel、rocBLAS BF16/FP16、事件计时、pinned 内存都工作。
2. **Radiance 引擎在 WSL2 上不能启动**：它的 AQL 设备后端硬依赖 `/dev/kfd`，而 WSL2 只有 `/dev/dxg`（ROCDXG）。这不是算子缺失，是平台/后端阻塞。
3. **17 个历史缺失算子已被上游解决 16 个**：4 个在 libr3d，12 个在 libgeneric；最后 1 个 `attn_prefix_self` 的内核已编译进 libr3d，只是没有 row。本交付包提供一行注册补丁，构建后行表 245→246。
4. **没有生成图，因此没有 1024²/2048² 秒数、没有 ComfyUI 加速比、没有品质结论**。这些阶段全部标记 NOT_RUN/BLOCKED，不用 R9700 或历史 Windows 数据推算。
5. **推荐 Decision C（RDNA3/平台移植 + 原生 Linux 验证）**，不是完整引擎替换，也不是立即产品化。

## 目录

| 目录/文件 | 内容 |
|---|---|
| `EXECUTIVE_SUMMARY_CN.md` | 一页产品技术摘要（给孟总） |
| `PRODUCT_INTEGRATION_GUIDE_CN.md` | 可迁移技术与集成边界 |
| `REPRODUCTION_GUIDE_CN.md` | 当前 WSL2 环境的真实复现步骤 |
| `NATIVE_LINUX_VALIDATION_GUIDE.md` | 原生 Linux + 7900 XTX 的 G7 验收指南 |
| `RELEASE_DECISION.md` | G0–G7 门禁与最终选型 |
| `LIMITATIONS.md` | 已知限制、未完成项、禁止外推 |
| `LICENSE_REVIEW.md` | Apache-2.0 + Qwen Research License |
| `manifests/` | 源码/模型/构建/环境 manifest |
| `scripts/` | 00–10 一键脚本（含失败码） |
| `reports/` | R00–R08 完整报告副本 |
| `patches/` | `attn_prefix_self` 最小补丁 |
| `product_kernels/` | 可迁移 kernel 候选与提取说明（未实测） |
| `integration_patches/` | 面向现有产品的集成补丁/说明（未实测） |
| `tests/` | R00 测试源码与 R04 测试计划 |
| `benchmarks/` | 冻结矩阵与原始数据索引 |
| `evidence_index/` | 证据索引（路径 + SHA256） |

## 快速开始

```bash
# 0) 环境自检（WSL2）
sudo bash scripts/00_check_environment.sh

# 1) GPU 物理准入（需要 sudo 安装 ROCm/ROC DXG）
sudo bash scripts/01_validate_gpu.sh

# 2) 构建 Radiance（需要源码与 ROCm）
bash scripts/02_build_radiance.sh

# 3) 模型准备（IQ8R，16.13 GiB）
bash scripts/03_prepare_models.sh

# 4) 首图（当前 WSL2 预期在 AQL init 失败；脚本会明确报 BLOCKED）
bash scripts/04_generate_first_image.sh
```

## 代码交付

- 分支：`mission/qir-radiance-1.0-wsl2-gfx1100`
- Draft PR：https://github.com/AIwork4me/qwen-image-rocm/pull/23 （base `main`，未合并）
- 最新提交：`41f480d`

所有脚本：
- 依赖明确、路径可配置（环境变量）；
- 日志写入 `QIR_LOG_DIR`；
- 失败返回非零；
- 不覆盖已有证据（时间戳目录）；
- 参数冻结。

## 状态总表

| Gate | 状态 |
|---|---|
| G0 WSL GPU Qualification | **PASS** |
| G1 Radiance Build Qualification | **PASS** |
| G2 Full GPU Compute Qualification | **BLOCKED**（AQL/`/dev/kfd`） |
| G3 Numerical Qualification | **PARTIAL**（R00 GEMM PASS；R04 row 数值 NOT_RUN） |
| G4 Performance Qualification | **NOT_RUN** |
| G5 Quality Qualification | **NOT_RUN** |
| G6 Technology Transfer Qualification | **PARTIAL**（补丁/文档/脚本；无独立 A/B） |
| G7 Native Linux Production Qualification | **NOT_RUN** |

## 证据入口

- 报告：`reports/`
- 证据索引：`evidence_index/EVIDENCE_INDEX.csv`
- 原始证据：`C:\\Users\\Rocm\\Desktop\\Meng\\evidence\\`（R00–R04）
- 模型/构建哈希：`manifests/`

## 重要声明

本交付包**不**声称：
- Radiance 已在 7900 XTX 上完成 Qwen-Image 生成；
- 有任何性能提升；
- 有任何品质非劣效；
- WSL2 数据等于原生 Linux 产品性能。

本交付包**只**声称：
- 真实 GPU 通过了 R00；
- Radiance 2.9.0 可在 gfx1100 上构建；
- Qwen-Image 2.1 IQ8R 容器可解析且哈希冻结；
- 引擎级阻塞已定位到 KFD/AQL；
- 17 个算子缺口已在上游解决 16 个，最后 1 个完成注册补丁；
- 所有未执行项都被如实标记。
