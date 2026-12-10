# 技术转移验收说明 — 致孟总产品研发团队

> 本文件回答七个问题。所有数字来自 2026-12-10 在 RX 7900 XTX 上的真实运行，平台为 **Windows Native + ROCm 7.14.1**。凡未实测处均标注 `NOT_ESTABLISHED`。

## 1. 现在能使用什么

**能用的：**
- 统一 GEMM 评测与数值判定器（位级 + 统计，fail-closed；8/8 变异检出）。
- 18 形状 BF16 GEMM 基线（88.1–94.2 TFLOPS）。
- 显存归因方法（Windows 计数器，按进程 dedicated/shared）。
- VAE Conv3d→Conv2d 特化（算子级，位级一致，1.64×）+ 时间核护栏。
- 运行时护栏、Profile 状态机、回退机制、验收脚本。
- 显式 SDK 身份记录（SDK 版本与 HIP 版本分离）。
- `python -m qir_xtx.qualify` CLI（存在、可运行；GPU 验收路径未实现）。

**现在不能启用的（已从推荐列表剔除）：**
- 任何 EXACT GEMM 加速表（0 条）。
- Attention 融合后端（当前栈不可用）。
- Fused QKV（不位级一致 + 显存代价）。
- 22 GiB / 低显存 Profile（未达成）。
- 激活本身：本构建无运行时实现，激活返回 `ACTIVATION_NOT_IMPLEMENTED`，状态最多 `CONFIG_VALIDATED`。

## 2. 能提高多少性能

已验收范围内：**0%**。

| 项目 | 平台 | 分辨率 | Steps | Stock | Optimized | 降低 | 品质 |
|---|---|---|---:|---:|---:|---:|---|
| GEMM 18 形状 | Win/ROCm 7.14.1 | — | — | 88.1–94.2 TFLOPS | 无合格候选 | 0% | — |
| VAE conv1 算子 | Win/ROCm 7.14.1 | 64×64 latent | — | 0.2285 ms | 0.1392 ms | 39.1% (1.64×) | 位级一致 |
| Fused QKV | Win/ROCm 7.14.1 | M=8160–16384 | — | 9.16–18.16 ms | 9.09–17.88 ms | 0.7–1.6% | 不位级一致 → 拒绝 |

VAE 算子收益不能折算为整段 VAE 或整模型收益（占比未测）。

## 3. 图像品质是否一致

- 同配置重复：**PNG 字节一致**（2 次）。
- 改驻留策略：像素改变（58.8% 像素差，最大通道差 53）。
- 全轨迹逐 tensor 哈希：`NOT_ESTABLISHED`（ComfyUI 未暴露）。
- 因此：产品侧必须同时冻结"权重 + 驻留契约 + attention 实现 + VAE 路径"，否则无法声称 EXACT。

## 4. 24 GB 是否足够

| 配置 | Steps | 时间 | 专用显存峰值 | 共享内存溢出 | 状态 |
|---|---:|---:|---:|---:|---|
| 1024² | 24 | 58.9 s | 22.42 GiB | 2.88 GiB | 可运行，有溢出 |
| 2048² | 24 | 223.2 s | 22.42 GiB | 4.69 GiB | 可运行，有溢出 |
| 2048² | 40 | 355.5 s | **22.46 GiB** | **4.37 GiB** | 可运行，**未达 22 GiB** |
| 1920×1088 | 40 | 135.4 s | NOT_ESTABLISHED | — | 可运行 |

结论：能跑，但不干净；溢出即系统内存迁移，性能代价未分离测量。22 GiB 目标未达成。

## 5. 如何集成

见 `00_README_CN.md` 第 5 节，命令均为真实可执行脚本；当前唯一合法结果是"基线 + 拒绝启用"。

## 6. 如何保护产品

默认 OFF、显式 SDK 身份（HIP 不冒充 SDK）、完整 GEMM 签名键、manifest 失败即关闭、空表拒绝、未知签名回退、原子状态写入、显式回退（`OFF` 不证明 Stock 已恢复）、分层健康检查、数值与派发分离。详见 `07_RUNTIME_GUARD_CN.md`、`RUNTIME_STATE_CONTRACT.md`、`SDK_IDENTITY_CONTRACT.json`。

## 7. 正式商品化还有什么阻塞

1. 运行时实现缺失：`ACTIVE` / `ACTUAL_DISPATCH_VERIFIED` 不可达，激活返回 `ACTIVATION_NOT_IMPLEMENTED`。
2. ROCm 10.2 环境（当前 7.14.1；且开发机 hipBLASLt/MIOpen 未暴露版本，严格 SDK 身份无法建立）。
3. Native Linux XTX 全部验收（本包未在 Linux 运行；qualify GPU 路径返回 `QUALIFICATION_NOT_IMPLEMENTED`）。
4. WSL2 对等科研轨（当前缺失）。
5. 整模型逐 tensor EXACT。
6. F0 真实源码、Editing、CPU OpenVINO TE、OCR、人工复核、16h 稳定性。
7. 产品负责人验收。

**产品准入结论：`PRODUCT_ADMISSION_NOT_ESTABLISHED`。**
