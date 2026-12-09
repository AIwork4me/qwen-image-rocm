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
升级 ROCm/PyTorch、不会修改产品源码、不会删除其它节点。若检测到 QIR2.0 旧
`qir20_exact_gemm` 节点（可能在 import 时自动启用 TunableOp），安装默认拒绝；
需要显式 `QIR21_ALLOW_LEGACY_COEXIST=1` 才能共存。升级已安装的 2.1 包时，旧
的受管文件先备份到 `.qir21_backup.*`，用户文件不删除。

## 启用（专用 Worker）

```bash
# Stock
QIR21_EXACT_GEMM=off QIR21_VAE_CONV2D=off python main.py --listen 127.0.0.1 --port 8188

# Combined
QIR21_EXACT_GEMM=on QIR21_VAE_CONV2D=on python main.py --listen 127.0.0.1 --port 8188
```

`auto` 不会在 W7900 profile 上自动开启（`auto_enable_allowed=false`）。
`on` 仍然必须通过平台、环境、Operator、State 四层 Guard。

## 健康检查（模式化，禁止用 rc=0 冒充全部 PASS）

```bash
python scripts/health_check.py --mode package   --out /tmp/qir21_package.json
python scripts/health_check.py --mode preflight --out /tmp/qir21_preflight.json
python scripts/health_check.py --mode runtime   --out /tmp/qir21_runtime.json
python scripts/health_check.py --mode physical  --out /tmp/qir21_physical.json
```

- `package`：manifest/表/证据引用；CPU 可跑。
- `preflight`：GPU、软件栈、Validator、缓存、四层 Guard；不激活。
- `runtime`：真实激活 + 实际 GEMM dispatch 自检 + 回退可见性。
- `physical`：runtime + 真实 VAE 算子自检；仅是算子级物理自检。

每个模式有独立成功条件与退出码；`product_qualified` 始终为 false，产品准入
始终为 `PRODUCT_ADMISSION_NOT_ESTABLISHED`，除非另有真实产品验收。

## 回退

```bash
scripts/rollback.sh /path/to/ComfyUI
# 然后重启 Worker（必须）
```

TunableOp 结果无法通过公开 API 清除；进程内 `enable(False)` 会恢复 stock
dispatch，但该 Worker 被标记为 TAINTED。要保证全新 stock 状态，必须重启
Worker；`ROLLBACK_TEST_RESULTS.json` 记录了真实安装→启用→生成→关闭→回退→
stock 生成的证据。
