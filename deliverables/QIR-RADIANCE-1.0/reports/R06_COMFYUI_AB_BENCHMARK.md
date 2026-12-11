# R06 — Radiance vs ComfyUI 公平 A/B 基准

日期：2026-12-11
状态：**NOT_RUN**
原因：Radiance 引擎无法在 WSL2 启动（R03）；ComfyUI 也未在同一个 WSL2 + ROCm 7.2.4 环境中安装和冻结。没有可比较的两条真实执行链。

---

## 1. 对比前提（未满足）

本任务要求：

- 同一台 RX 7900 XTX；
- 同一 WSL2 Ubuntu 24.04；
- 同一 ROCm 环境；
- 同一模型基础权重 / 量化 / Text Encoder / VAE；
- 同一 Prompt / Seed / Latent / 分辨率 / Steps / CFG / Scheduler / dtype / Batch；
- 标准 ComfyUI（Baseline A）与优化 ComfyUI（Baseline B）两条基线；
- 导出/注入初始 latent，消除 RNG 差异；
- 任何无法对齐的项明确标注 `CROSS_ENGINE_COMPARISON_WITH_CONFOUNDERS`。

本轮这些前提**一条也没有同时满足**：
1. Radiance 引擎 0 次生成；
2. ComfyUI 未安装到该 WSL2；
3. 没有共享的初始 latent；
4. 没有同权重 IQ8R 的 ComfyUI 等价物；
5. 没有 ComfyUI ROCm 的性能数据。

---

## 2. 结果表

| 分辨率 | Steps | 标准 ComfyUI | 优化 ComfyUI | Radiance | 相对标准加速比 | 相对优化加速比 | 品质结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| 1024² | 20 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |
| 1024² | 40 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |
| 2048² | 20 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |
| 2048² | 40 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |

加速比公式（未使用）：
`Speedup = Baseline Latency / Radiance Latency`
`Latency Reduction = 1 - Radiance Latency / Baseline Latency`

---

## 3. 历史数据为什么不能用

QIR-XTX-1.0 / QIR-KERNEL-2.0 曾在 **Windows Native ROCm** 上测过 ComfyUI BF16（例如 1024²/24 steps 冷启动 46.67–61.08 s；2048²/40 steps 355.47 s）。这些数字不能用于本报告，因为：

- 平台不同（Windows Native ROCm vs WSL2 ROCm 7.2.4）；
- 引擎不同（ComfyUI 单独运行 vs Radiance 对照）；
- 模型/量化/步数不同（BF16 vs IQ8R，24 vs 20/40 steps）；
- 温度/后台负载/驱动版本未对齐；
- 它们是“冷启动含加载”，不是同条件热运行。

把它们放在同一张表里会制造虚假加速比，因此本报告只登记为历史上下文，不作为 A/B 结果。

---

## 4. 需要什么才能执行 R06

1. P0：Radiance 在原生 Linux 或 WSL HSA 后端可运行；
2. 在同一个 WSL2/ROCm 环境安装 ComfyUI，冻结版本、PyTorch/ROCm wheel、启动参数；
3. 准备 Baseline A（默认）与 Baseline B（QIR-KERNEL-2.0 已验证的优化组合）；
4. 建立同权重/同 latent 的对照：
   - IQ8R 在 ComfyUI 没有等价实现 → 只能做产品级对比，并标 `CROSS_ENGINE_COMPARISON_WITH_CONFOUNDERS`；
   - BF16 或 FP8 需要同容器/同量化才能做严格 kernel 加速比；
5. 冻结 3 冷 + 2 预热 + 10 热，记录失败/OOM。

在这些完成前，R06 = NOT_RUN，不能宣称“Radiance 比 ComfyUI 快”。

---

## 5. 结论

- 本轮**没有**建立公平的 ComfyUI 基线；
- 因此**没有**端到端加速比；
- 任何“相对 ComfyUI 的提升”都必须等 R03/R05 打通后再测，不能引用 R9700 或历史 Windows 数据。
