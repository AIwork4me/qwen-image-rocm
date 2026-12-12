# MISSION QIR-BF16-1.1 状态账本

- 分支：`mission/qir-bf16-1.1-rocm102-wsl2`（基于 `bd84667`，即 PR #25 / QIR-KERNEL-2.0 HEAD）
- 平台：WSL2 Ubuntu 24.04.3 + RX 7900 XTX (gfx1100, 24536 MiB)
- 启动时间：2026-12-12 08:00 (+08:00)

## 环境决策记录

| 时间 | 决策 | 依据 |
|---|---|---|
| 08:10 | WSL 现有 ROCm 为 7.2.4（apt 版），不满足本任务 10.2 红线 | `/opt/rocm/.info/version` = 7.2.4 |
| 08:15 | repo.radeon.com apt 源最高 7.2.4，**无 10.x apt 通道** | apt 索引列举 |
| 08:17 | ROCm Core SDK 10.2.0 官方 Linux 发行物 = TheRock tarball：`stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx110X-all-10.2.0.tar.gz`（2.85GB，2026-11-18 构建） | 官方索引 |
| 08:20 | torch 栈锁定（与 Windows 10.2 科研环境同版本 2.14.0）：torch-2.14.0+rocm10.2.0 / amd_torch_device_gfx1100-2.14.0+rocm10.2.0 / torchvision-0.29.0+rocm10.2.0 / amd_torchvision_device_gfx1100-0.29.2+rocm10.2.0 / triton-3.9.0+git0a6e13e6.rocm10.2.0（全部 cp312 linux） | `stable.repo.amd.com/rocm/pytorch/whl-next/` |
| 08:23 | B00 电池：hipcc(10.2) 重编 r00 全 PASS；rocBLAS BF16 4096³=94.60 TFLOPS；全库加载自 10.2 发行物（内置 librocdxg） | 实测 |
| 08:26 | torch 2.14.0+rocm10.2.0 venv 冒烟 PASS；SDPA 融合后端 aotriton.images 缺失（同 Windows 根因）；triton 3.9 PASS | 实测 |
| 08:48 | ComfyUI 0.43.0（10.2 栈）端到端 PASS；Radiance 7.2 存量栈复验 PASS | 实测 |
| 08:20 | librocdxg 上游已弃用（并入 rocr-runtime/libhsakmt）；ROCm ≥7.13 无需 HSA_ENABLE_DXG_DETECTION；本机保留 rocdxg-roct 1.2.2 作为回退 | 本地 librocdxg README |

## 阶段状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| B00 物理准入 | **PASS** | 10.2 环境建立+电池全 PASS+ComfyUI/Radiance 端到端；rocprofv3 输出捕获 PARTIAL |
| B01 产品基线 | NOT_RUN | ComfyUI bf16 基线（F0 等价配方，见 SOURCE_EVIDENCE_INDEX） |
| B02 Radiance 普查 | NOT_RUN | 2.9.0 消化完成（见继承索引）；最新版本核查待做 |
| B03–B10 | NOT_RUN | |
| B11 品质门禁 | NOT_RUN | 自 B03 起贯穿 |
| B12 产品包 | NOT_RUN | |
| B13 稳定性 | NOT_RUN | |
| B14 收尾 | NOT_RUN | |

## 门禁

ROCM_10_2_WSL2_GATE=PASS, GPU_EXECUTION_GATE=PASS；其余 11 门禁 NOT_RUN。

## 资产不可访问记录

- 七份实测资料原文（00–06）：本机不存在，仅任务书 §5 引用表格可用 → `SOURCE_EVIDENCE_INDEX.md`
- 孟总真实 F0 源码（qwen_f0.py / 私有依赖 / 产品 workflow）：不可访问 → B01 采用 F0 等价配方并标注差异
- moduoduo-Runtime-Image / Hardwear-Station-AMDTest 最新版 diff：PENDING（github 限速，codeload 拉取待做）
