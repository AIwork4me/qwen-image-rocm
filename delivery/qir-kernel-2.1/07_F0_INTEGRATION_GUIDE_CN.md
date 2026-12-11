# F0 产品集成契约（未物理验证）

> 当前状态：`F0_PRODUCT_BASELINE_PENDING`。本仓库没有孟总真实 F0 源码、
> `qwen_f0.py`、私有依赖和三参考图编辑工作流，因此**没有**对 F0 做 A/B/C/D，
> 也没有生成可直接套用的私有 Patch。以下契约是产品侧集成与验收的唯一依据。

## 1. 最小集成点

1. 用产品 ComfyUI Python 安装交付包并链接自定义节点：
   ```bash
   QIR21_PYTHON=/path/to/comfyui/python \
   delivery/qir-kernel-2.1/scripts/install.sh /path/to/ComfyUI
   ```
2. 启动**专用 Worker**（不要与其它模型/节点共享进程），先跑 Stock：
   ```bash
   python /opt/qir-kernel-2.1/scripts/worker.py /path/to/ComfyUI --mode stock
   ```
3. 在专用 Worker 中启用：
   ```bash
   python /opt/qir-kernel-2.1/scripts/worker.py /path/to/ComfyUI --mode combined
   ```
4. F0 必须提供与 B-REF 相同的冻结输入：BF16 权重、prompt、conditioning、
   seed、sampler、scheduler、sigmas、steps、分辨率、attention 路径。

## 2. F0 需要提供

| 项目 | 用途 |
|---|---|
| F0 精确 commit / 分支 | 冻结 Baseline |
| `qwen_f0.py` 及私有依赖清单 | 定位最小集成点 |
| BF16 24/40 步原始 workflow | A/B/C/D |
| T2I workflow | 质量对比 |
| 三参考图 Editing workflow | 编辑语义验收 |
| 原始性能 baseline（逐 step） | 真实收益计算 |
| 产品质量验收标准 | 人工评审门禁 |
| RX 7900 XTX Linux 环境 | Gate XTX |

## 3. 验收顺序

1. F0 Stock 与 B-REF 在同一 1024²/24 输入上的 latent/pixel 对比（若不同，
   记录 F0 语义差异，不强行对齐）。
2. F0 A/B/C/D 四臂，独立进程，配对 seed。
3. 24/24 与 40/40 DiT 轨迹、VAE float/RGBA、PNG 像素、OCR。
4. 实际编辑工作流（多参考图顺序、`ref_latents` guard、identity）。
5. 24GB 显存与 16h 长窗；未通过则保持 `PRODUCT_ADMISSION_NOT_ESTABLISHED`。

## 4. 禁止事项

- 不得把 W7900 的 Solution ID 直接复制到 F0/XTX；
- 不得在共享进程里启用 TunableOp 后不重启就回退；
- 不得用 B-REF 收益替代 F0 收益；
- 不得用 24 步外推 40 步；
- 不得默认启用 Tiled VAE 或任何精度降级。

## 2.2.1 工程边界（待 GPU 重新验收）

本版本为 CPU 工程候选。历史 W7900 数值/性能结果仅适用于原已测版本。
安装使用新版本独立目录，不覆盖既有不同内容；停止旧 Worker 后先人工核实并移除
旧 QIR 链接，旧包及用户文件保留。回退仅解除本版本拥有的链接，不杀外部 PID，
不递归清理包目录。任何 GPU 行为改动需要重新物理验收；产品准入仍未建立。
