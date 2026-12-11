# 已知限制与未完成事项

日期：2026-12-11

## 1. 平台限制（阻断级）

### L1 — Radiance AQL 后端依赖 `/dev/kfd`
- `core/device/aql.cpp:386` `open("/dev/kfd")`；失败后 `std::abort()`，没有 host fallback。
- WSL2 只提供 `/dev/dxg`（ROCDXG/librocdxg），不暴露 KFD ioctl。
- 影响：引擎级 GPU 执行、模型加载、所有生成阶段全部无法开始。

### L2 — libr3d 能力探测依赖 KFD sysfs
- `libr3d/r3d_rows.cpp:3283-3310` 读 `/sys/class/kfd/kfd/topology/nodes`。
- WSL 无此 sysfs，`rad_plugin_open()` 返回 -18（RAD_E_UNSUPPORTED）。
- 影响：即使 L1 解决，libr3d 的 4 个图像算子（attn_dense、conv2d_nhwc、gemm_nt_bias、qk_norm_rope）仍会被排除。

## 2. 模型限制

### L3 — FP8 容器被 2.9.0 拒绝
- 2.9.0 README 明确拒绝 1.x legacy block-FP8；FP8 仓库存在但未完成容器级复核（hf-mirror 429）。
- 当前可服务路径是 IQ8R；FP8 与 IQ8R 数值语义不同，不能互相替代。

### L4 — 24 GB 显存未验证
- 容器 16.13 GiB；1024²/2048² 的 KV/activation/arena 峰值未测。
- 2048² 可能 OOM；不得以降分辨率/步数来“规避”。

### L5 — 模型许可非商用
- Qwen-Image 2.1 为 Qwen Research License；产品化需替换模型或取得授权。

## 3. 证据限制

### L6 — 没有 ComfyUI 同环境基线
- ComfyUI 未安装到 WSL2 + ROCm 7.2.4；无同初始 latent；无 Baseline A/B。
- 历史 Windows 数据不可比，未使用。

### L7 — 没有品质数据
- 没有生成图，PSNR/SSIM/LPIPS/CLIP/OCR 全部未执行。
- 不能宣称“品质无退化”。

### L8 — 没有硬件计数器
- WSL 下 rocprof/rocm-smi 受限；本包不伪造 GPU 时钟/温度/功耗/硬件计数器。
- R00 的 rocBLAS 数字是 WSL2 研究数据，不是产品性能。

### L9 — WSL 内存默认 15 GiB
- 模型加载可能受 host RAM 限制；本轮未改 `.wslconfig` 做 24 GiB 复测。

### L10 — r3d_selftest `--list` 末尾段错误
- 行表能完整打印，退出时 SIGSEGV；不影响行注册证据，但属于工具缺陷，需上游修复。

## 4. 未完成事项

| 项 | 状态 | 阻塞 |
|---|---|---|
| G2 全 GPU dispatch | BLOCKED | L1/L2 |
| R04 row 数值测试 | NOT_RUN | 无 selftest case + 引擎阻塞 |
| 1024²/2048² 首图 | NOT_RUN | L1 |
| 冷/热性能矩阵 | NOT_RUN | L1 |
| ComfyUI A/B | NOT_RUN | L1 + 未安装 ComfyUI |
| 24 prompts 品质集 | NOT_RUN | L1 |
| 原生 Linux G7 | NOT_RUN | 无原生 Linux 机器 |
| FP8 容器复核 | BLOCKED | 429 + 引擎不启动 |
| 上游 PR | 未推送 | 无 GitHub 凭据/分支授权 |

## 5. 禁止外推

- 不得用 R9700（gfx1201）的 10.5 s / 61 s 推算 7900 XTX；
- 不得用 R00 rocBLAS 数字推算图像生成时间；
- 不得把 WSL2 数字当作原生 Linux 产品性能；
- 不得把“源码注册”当作“GPU 实际执行”；
- 不得把 Hybrid/CPU 结果标为 Strict GPU PASS（本轮没有生成，故无此风险）。
