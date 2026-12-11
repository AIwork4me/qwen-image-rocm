# QIR-KERNEL-2.1 Linux 质量保持加速交付包

**唯一推荐入口。** 范围：Qwen-Image 2.1 BF16，Linux ROCm，gfx1100 W7900 48GB
参考基线。**生产默认 OFF**。F0 产品基线 `F0_PRODUCT_BASELINE_PENDING`；RX 7900
XTX `TARGET_HARDWARE_PENDING`；产品准入 `PRODUCT_ADMISSION_NOT_ESTABLISHED`。

## 先读什么

1. `TECHNOLOGY_TRANSFER_ACCEPTANCE_CN.md` — 孟总六问六答，先看这个。
2. `02_QUICKSTART_CN.md` — 可直接执行的命令。
3. `10_EVIDENCE_AND_LIMITATIONS_CN.md` — 哪些结论有效、哪些已撤回、还缺什么。
4. `03_PRODUCTION_INTEGRATION_CN.md` — 生产集成与 Worker 隔离。
5. `LEGACY_VERSION_MIGRATION_GUIDE_CN.md` — 从 2.0 迁移。
6. `08_RX7900XTX_QUALIFICATION_CN.md` — 目标硬件 12 项验收。

## 包含

- `src/gemm_dispatch.py`：EXACT BF16 GEMM（15 Shapes，TunableOp 只读查找表）。
- `src/vae_dispatch.py`：单帧 WanVAE Conv3D→Conv2D，Guard 限 BF16/CUDA/T=1。
- `src/runtime_guards.py` / `runtime_state.py`：四层 Guard 与进程状态检查。
- `scripts/install.sh` / `health_check.py` / `rollback.sh` / `reproduce.sh`。
- `scripts/benchmark_abcd.sh`：A/B/C/D 四臂组合实验。
- `scripts/qualify_w7900_linux.sh` / `qualify_rx7900xtx_linux.sh`。
- `configs/`：Solution Table（SHA256 固定）、Validator、W7900/XTX profile。
- `integrations/comfyui/qir21_dispatch/`：不改 ComfyUI 源码的适配节点。
- `patches/`：可选源码级 VAE patch（与上游 PR 对齐）。
- `evidence/`：性能、质量、Guard、回退证据；`evidence/provenance/` 为逐 Shape
  选型证据链。

## 最小命令

```bash
# CPU：包完整性 / 证据引用
python scripts/health_check.py --mode package --out /tmp/qir21_package.json

# 安装（不启用）；无 GPU 的包级验证显式用 --cpu-only
QIR21_PYTHON=/path/to/comfyui/python scripts/install.sh /path/to/ComfyUI

# GPU：环境 preflight（不启用）
python scripts/health_check.py --mode preflight --out /tmp/qir21_preflight.json

# Dedicated Worker（设置相同 QIR21_INSTALL_DIR 后）
python /opt/qir-kernel-2.1/scripts/worker.py /path/to/ComfyUI --mode stock
# 停止前一进程后，GPU 重新验收时才启动 combined
python /opt/qir-kernel-2.1/scripts/worker.py /path/to/ComfyUI --mode combined

# 回退后必须重启 Worker
scripts/rollback.sh /path/to/ComfyUI
```

## 明确不做

不改精度、不改步数/权重/CFG/sampler/scheduler/prompt、不默认 Tiled VAE、
不现场 Autotune、不自动改生产默认、不把 W7900 Table 授权给 XTX、不覆盖用户
文件、不删除用户缓存/其它节点。健康检查 `rc=0` 只代表当前模式通过，不代表
产品资格。

## 2.2.1 工程边界（待 GPU 重新验收）

本版本为 CPU 工程候选。历史 W7900 数值/性能结果仅适用于原已测版本。
安装使用新版本独立目录，不覆盖既有不同内容；停止旧 Worker 后先人工核实并移除
旧 QIR 链接，旧包及用户文件保留。回退仅解除本版本拥有的链接，不杀外部 PID，
不递归清理包目录。任何 GPU 行为改动需要重新物理验收；产品准入仍未建立。
