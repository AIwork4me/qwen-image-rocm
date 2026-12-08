# 生产集成指南（W7900 参考 / F0 待接）

## 交付边界

| 能力 | 状态 |
|---|---|
| EXACT BF16 GEMM（15 shapes） | W7900 参考基线已验证 |
| Singleton Conv3D→Conv2D VAE | W7900 参考基线已验证 |
| 组合 A/B/C/D | 见 `04_PERFORMANCE_REPORT_CN.md` |
| Runtime Guard / 回退 | 已实现并有故障注入与真机回退测试 |
| F0 产品集成 | `F0_PRODUCT_BASELINE_PENDING` |
| RX 7900 XTX 24GB | `TARGET_HARDWARE_PENDING` |
| 生产默认开启 | **否**，默认 `off` |

## 安装（不改 ComfyUI 源码）

```bash
QIR21_PYTHON=/path/to/comfyui/python \
  scripts/install.sh /path/to/ComfyUI
```

安装只复制到 `/opt/qir-kernel-2.1` 并在 `custom_nodes/` 建一个符号链接；不会
升级 ROCm/PyTorch、不会修改产品源码、不会删除其它节点。

## 启用（专用 Worker）

```bash
# Stock
QIR21_EXACT_GEMM=off QIR21_VAE_CONV2D=off python main.py --listen 127.0.0.1 --port 8188

# Combined
QIR21_EXACT_GEMM=on QIR21_VAE_CONV2D=on python main.py --listen 127.0.0.1 --port 8188
```

`auto` 不会在 W7900 profile 上自动开启（`auto_enable_allowed=false`）。
`on` 仍然必须通过平台、环境、Operator、State 四层 Guard。

## 健康检查

```bash
python scripts/health_check.py --out /tmp/qir21_health.json
```

检查真实 GEMM dispatch、未知 shape 回退、VAE Conv2D 算子 bitwise、回退状态。
任何失败均 fail-closed。

## 回退

```bash
scripts/rollback.sh /path/to/ComfyUI
# 然后重启 Worker（必须）
```

TunableOp 结果无法通过公开 API 清除；进程内 `enable(False)` 会恢复 stock
dispatch，但该 Worker 被标记为 TAINTED。要保证全新 stock 状态，必须重启
Worker；`ROLLBACK_TEST_RESULTS.json` 记录了真实安装→启用→生成→关闭→回退→
stock 生成的证据。
