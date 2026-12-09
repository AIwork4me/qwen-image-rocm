# 快速开始（CPU 可做的步骤与 GPU 步骤分开）

所有命令在 `delivery/qir-kernel-2.1/` 目录下执行。默认不改生产配置；所有优化
默认 OFF。

## 0. 包完整性（CPU，无 GPU）

```bash
python scripts/health_check.py --mode package --out /tmp/qir21_package.json
```

成功条件：manifest Hash、Solution Table SHA256/Validator、15 条 Shape、证据引用
全部有效。`rc=0` 只代表包完整性，不代表 GPU 或产品资格。

## 1. 安装（不启用）

```bash
QIR21_PYTHON=/path/to/comfyui/python scripts/install.sh /path/to/ComfyUI
```

没有 GPU、只做包级安装验证时，显式使用：

```bash
QIR21_CPU_ONLY=1 QIR21_PYTHON=python3 scripts/install.sh --cpu-only /path/to/ComfyUI
```

该模式标记 `CPU_ONLY_INSTALL_NO_GPU_CLAIM`，不是 GPU 安装实测。安装检测到
QIR2.0 旧 `qir20_exact_gemm` 节点会默认拒绝；先按
`LEGACY_VERSION_MIGRATION_GUIDE_CN.md` 迁移。

## 2. 环境 Preflight（需要 GPU，不启用）

```bash
python scripts/health_check.py --mode preflight --out /tmp/qir21_preflight.json
```

硬件/软件/Validator/缓存/进程状态任一不匹配即 fail-closed，不加载优化。

## 3. Stock 与启用（Dedicated Worker）

```bash
# Stock
QIR21_EXACT_GEMM=off QIR21_VAE_CONV2D=off python main.py --port 8188

# Combined（仍需通过四层 Guard）
QIR21_EXACT_GEMM=on QIR21_VAE_CONV2D=on python main.py --port 8188
```

`auto` 不会在 W7900 profile 上自动开启（`auto_enable_allowed=false`）。

## 4. Runtime / Physical Operator 自检

```bash
python scripts/health_check.py --mode runtime  --out /tmp/qir21_runtime.json
python scripts/health_check.py --mode physical --out /tmp/qir21_physical.json
```

`physical` 只做真实 GPU 算子级自检（GEMM dispatch + VAE operator），**不是**
产品准入，也不是 16h 稳定性或 F0 验收。

## 5. 四臂复现

```bash
QIR21_PYTHON=/path/to/python scripts/benchmark_abcd.sh 1024 1024 24 1 abcd_1024
```

只复现实验；2048²/24 的 14.398% 有顺序/allocator 混杂，不作为产品收益。

## 6. 回退

```bash
scripts/rollback.sh /path/to/ComfyUI
# 必须重启 Worker，才能保证全新 stock TunableOp 状态
```

## 7. 后续真实验收（尚未完成）

```bash
scripts/qualify_w7900_linux.sh /path/to/out
scripts/qualify_rx7900xtx_linux.sh /path/to/out
```

XTX 脚本在非 24GB gfx1100 机器上只写 `TARGET_HARDWARE_PENDING`，不会伪造 PASS。
