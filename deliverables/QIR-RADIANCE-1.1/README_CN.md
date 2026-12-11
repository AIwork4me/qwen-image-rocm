# QIR-RADIANCE-1.1 — Radiance 2.9.0 在 WSL2 + RX 7900 XTX 上的真实 GPU 推理

**一句话**：不伪造 `/dev/kfd`、不换原生 Linux，把 Radiance 的 AQL 后端改成“有 KFD 用 KFD、没有就走 ROCr/DXG”，在 WSL2 上完成了 Qwen-Image 2.1 IQ8R 的 1024²/2048² 真实图像生成，并留下可复核的 dispatch 轨迹与性能账本。

## 关键结果

| 项 | 结果 |
|---|---|
| 运行时 | ROCr/HSA AQL（Route A），无 HIP 提交后端、无 KFD 模拟 |
| 首个 1024²/20 步 | **18.07 s**（cond 0.047 / denoise 17.725 / decode 0.294） |
| 首个 2048²/20 步 | **102.59 s**（denoise 101.30 / decode 1.24） |
| 单图 dispatch | 10,032 次 / 42 种 kernel，全部 gfx1100 |
| IQ8R 计算 | 原生 INT8 W8A8，`v_wmma_i32_16x16x16_iu8`（ISA 级证据） |
| 确定性 | 固定种子三次独立进程 PNG SHA256 相同 |
| 模型加载 | 22.25–22.32 GiB 上卡，7.9–8.9 s |

## 三分钟复现

```bash
cd deliverables/QIR-RADIANCE-1.1
QIR_WORK=/home/rocm/qir bash scripts/00_check_environment.sh
QIR_WORK=/home/rocm/qir bash scripts/01_probe_runtime_capabilities.sh   # G01
QIR_WORK=/home/rocm/qir bash scripts/02_build_radiance_wsl2.sh          # G02 构建
QIR_WORK=/home/rocm/qir bash scripts/03_validate_gpu_runtime.sh         # G02 运行时
QIR_WORK=/home/rocm/qir bash scripts/04_validate_plugins.sh             # G03
QIR_WORK=/home/rocm/qir bash scripts/05_generate_first_image.sh         # G05
QIR_WORK=/home/rocm/qir bash scripts/06_verify_full_gpu_dispatch.sh     # G06
```

## 目录

- `reports/` — W00–W12 全部报告（中文）
- `patches/` — 3 个最小补丁（AQL WSL2、libr3d 发现+宽头 attention、attn_prefix_self）
- `scripts/` — 00–11 一键脚本
- `tests/` — HSA/HIP 物理探针
- `evidence/` — 图像、轨迹、账本、ISA
- `manifests/` — 环境/模型/构建冻结

## 已知限制

见 `LIMITATIONS.md`：ComfyUI A/B 未做、品质全量 144 例未做、事件等待仍为轮询、SDMA lane 缺失、无原生 Linux 对照。
