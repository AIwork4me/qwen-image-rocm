# QIR-KERNEL-2.1 Linux 质量保持加速交付包

**范围**：Qwen-Image 2.1 BF16，Linux ROCm，gfx1100 W7900 参考基线。
**状态**：科研 + W7900 参考资格；F0 产品基线 `F0_PRODUCT_BASELINE_PENDING`；
RX 7900 XTX `TARGET_HARDWARE_PENDING`；**生产默认未改变**。

## 包含

- `src/gemm_dispatch.py`：EXACT BF16 GEMM（15 shapes，TunableOp 只读查找表）。
- `src/vae_dispatch.py`：单帧 WanVAE Conv3D→Conv2D，Guard 限 BF16/CUDA/T=1。
- `src/runtime_guards.py` / `runtime_state.py`：四层 Guard 与进程状态检查。
- `scripts/install.sh` / `health_check.py` / `rollback.sh` / `reproduce.sh`。
- `scripts/benchmark_abcd.sh`：A/B/C/D 四臂真实组合实验。
- `scripts/qualify_w7900_linux.sh` / `qualify_rx7900xtx_linux.sh`。
- `configs/`：Solution Table（SHA256 固定）、Validator、W7900/XTX profile。
- `integrations/comfyui/qir21_dispatch/`：不改 ComfyUI 源码的适配节点。
- `patches/`：与上游 PR #17906 对齐的源码级 VAE patch（可选）。
- `evidence/`：性能、质量、Guard、回退的真实验核摘要。

## 快速开始

```bash
QIR21_PYTHON=/path/to/comfyui/python scripts/install.sh /path/to/ComfyUI
python scripts/health_check.py --out /tmp/qir21_health.json
QIR21_EXACT_GEMM=on QIR21_VAE_CONV2D=on /path/to/python main.py ...
```

## 明确不做

不改精度、不改步数/权重/CFG/sampler/scheduler/prompt、不默认 Tiled VAE、
不现场 autotune、不自动改生产默认、不把 W7900 Table 授权给 XTX。
