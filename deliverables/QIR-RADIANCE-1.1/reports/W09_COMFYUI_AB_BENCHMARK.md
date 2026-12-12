# W09 — 同环境 ComfyUI A/B

日期：2026-12-11
状态：**NOT_RUN**

## 1. 事实

- 本机没有 ComfyUI 安装（`/home/*/ComfyUI`、`/opt/ComfyUI` 均不存在）。
- QIR-KERNEL-2.0 的 ComfyUI 工作流与优化资产未随本仓库保存，本轮无法恢复。
- 公平 A/B 需要：同一 WSL2 + ROCm 环境、同一 Qwen-Image 2.1 权重（严格对照需 IQ8R）、同一 prompt/seed/scheduler/steps/CFG/分辨率、独立 Python 环境。

## 2. 为什么不填数字

任务书明确禁止填写推算数据。缺少同权重同参数基线时，任何“加速比”都不可归因于 Radiance Runtime。因此本报告只记录状态。

## 3. 若要完成（可执行步骤）

1. 建独立 venv，装与 ROCm 7.2.4 兼容的 PyTorch ROCm 轮子；
2. 部署 ComfyUI（Standard）与 QIR-KERNEL-2.0 的优化工作流；
3. 冻结 workflow JSON 与模型（IQ8R 若能导入；否则用 FP8 并明确标注“不同量化路径”）；
4. 以本交付的 `scripts/07_benchmark_radiance.sh` 同样的四格矩阵跑 3 冷 + 2 暖 + 10 热；
5. 报告“产品路径加速比 / Runtime 独立加速比 / Kernel 独立加速比 / 量化路径差异 / 品质差异”五项，分开陈述。

## 4. 结论

G09 **未达成**。Radiance 侧的四格矩阵已在 W08 完成，ComfyUI 侧缺失，无法给出加速比。
