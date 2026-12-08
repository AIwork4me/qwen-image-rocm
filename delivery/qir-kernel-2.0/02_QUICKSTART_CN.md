# QIR-KERNEL-2.0 快速开始（Linux / W7900）

## 0. 前提

| 项 | 要求 |
|---|---|
| OS | Linux（Ubuntu 24.04 已验证） |
| GPU | gfx1100 48GiB W7900-class（物理验证配置） |
| ROCm | 7.2.4 userspace / 7.1.3 driver |
| PyTorch | 2.10.0+rocm7.2.4.git3d3aa833 |
| rocBLAS | 5.2.0.dabb6df2b9 |
| ComfyUI | 0.43.0 `b5a4321`（本仓库 lab 配置） |
| 模型 | `qwen_image_2.1_bf16.safetensors`，SHA256 见 `06_HARDWARE_SUPPORT_MATRIX.md` |

不是这套栈时，安装可以继续，但运行时 `QIR20_EXACT_GEMM=auto` 会
fail-closed（不启用），日志会写明原因。

## 1. 安装（幂等）

```bash
cd <qwen-image-rocm>/delivery/qir-kernel-2.0
QIR20_PYTHON=/path/to/comfyui/venv/bin/python \
  scripts/install.sh /path/to/ComfyUI
```

安装只做两件事：

1. 复制交付包到 `/opt/qir-kernel-2.0`（可用 `QIR20_INSTALL_DIR` 改）；
2. 在 `ComfyUI/custom_nodes/` 下建立 `qir20_exact_gemm` 符号链接。

不修改 ComfyUI 源码，不修改产品 Runtime。

## 2. 自检

```bash
/opt/qir-kernel-2.0/scripts/health_check.py
```

期望看到：

- `dispatch.enabled = true`（仅匹配 W7900 指纹时）
- `tuning_is_enabled = false`
- `selftest_bitwise_vs_stock = true`
- `RESULT: PASS`

如果显卡/栈不匹配：`RESULT: DISABLED_FAIL_CLOSED`，这是正常的安全行为。

## 3. 启动 ComfyUI

按原有方式启动。日志应出现：

```text
[qir20] exact_gemm enabled=True profile=QIR20-EXACT-GEMM-W7900-LINUX-V1 ...
```

之后所有命中形状的 BF16 GEMM 使用精确 rocBLAS solution；未知形状保持
PyTorch 原路径。**不会在客户机上做任何 autotune。**

## 4. 查看命中

在 ComfyUI 中加一个 `QIR-2.0 Exact GEMM Status` 节点，或：

```bash
QIR20_GEMM_LOG=1 <comfyui python> -c "import src.gemm_dispatch as g; ..."
```

`QIR20_GEMM_LOG=1` 会统计实际出现的 `MxNxK` Linear 形状。

## 5. 关闭 / 回滚

```bash
# 临时关闭（不改文件）
QIR20_EXACT_GEMM=off <原来的启动命令>

# 永久回滚
scripts/rollback.sh /path/to/ComfyUI
# 需要连安装副本一起删除时：
QIR20_PURGE=1 scripts/rollback.sh /path/to/ComfyUI
```

回滚后重启 ComfyUI 即回到原路径。详见 `08_ROLLBACK_GUIDE_CN.md`。

## 6. 复验

```bash
scripts/reproduce.sh
scripts/qualify_w7900_linux.sh
```

两个脚本都会用解码像素（不是 PNG 文件字节）比较，并生成
`evidence/PERFORMANCE_SCOREBOARD.csv` 与门禁 JSON。
