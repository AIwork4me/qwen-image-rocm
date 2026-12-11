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
export QIR21_INSTALL_DIR=/opt/qir-transfer-2.2.1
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

## 3. Stock 与启用（仅限隔离参考环境）

```bash
# 使用产品 Python、绝对路径；在交付包目录执行
export QIR21_INSTALL_DIR=/opt/qir-transfer-2.2.1
export QIR21_PYTHON=/path/to/comfyui/python
export QIR21_COMFYUI_DIR=/path/to/ComfyUI
"$QIR21_PYTHON" scripts/health_check.py --mode package
scripts/install.sh "$QIR21_COMFYUI_DIR"
"$QIR21_PYTHON" "$QIR21_INSTALL_DIR/scripts/worker.py" "$QIR21_COMFYUI_DIR" --mode stock
# 停止 Stock Worker，再运行（GPU 待重新验收）
"$QIR21_PYTHON" "$QIR21_INSTALL_DIR/scripts/worker.py" "$QIR21_COMFYUI_DIR" --mode combined
```

等待 `QIR21 ACTIVATION_ACCEPTED`，再独立检查 HTTP/模型 readiness；这不是
Kernel 命中证明。启用失败时 launcher 返回非零并停止自己创建的子进程。
不要热切换模式；确认旧进程退出后重新启动 Stock。不得自动降级仍报告优化成功。

## 4. Runtime / Physical Operator 自检

```bash
python scripts/health_check.py --mode runtime  --out /tmp/qir21_runtime.json
python scripts/health_check.py --mode physical --out /tmp/qir21_physical.json
```

`runtime` 仅验证激活、表与数值自检；实际 GEMM 命中没有独立 trace 时为 NOT_OBSERVED。
`physical` 缺实际命中证据时返回非零，且 VAE 必须实际命中 Conv2D 并逐字节一致。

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

## 2.2.1 工程边界（待 GPU 重新验收）

本版本为 CPU 工程候选。历史 W7900 数值/性能结果仅适用于原已测版本。
安装使用新版本独立目录，不覆盖既有不同内容；停止旧 Worker 后先人工核实并移除
旧 QIR 链接，旧包及用户文件保留。回退仅解除本版本拥有的链接，不杀外部 PID，
不递归清理包目录。任何 GPU 行为改动需要重新物理验收；产品准入仍未建立。
