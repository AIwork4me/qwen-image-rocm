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

安装采用 Manifest 校验、独立版本目录和受管链接；不同版本或已有未知文件时拒绝覆盖。
先停止 Worker；迁移时将旧节点移出 custom_nodes，不启用共存覆盖。

## 启用（专用 Worker）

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
- `runtime`：真实激活 + 表加载与数值自检 + 回退可见性；不推断实际 GEMM 命中。
- `physical`：缺独立 GEMM 命中 trace 时不通过；VAE 必须实际 Conv2D 命中与字节一致。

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

## 2.2.1 工程边界（待 GPU 重新验收）

本版本为 CPU 工程候选。历史 W7900 数值/性能结果仅适用于原已测版本。
安装使用新版本独立目录，不覆盖既有不同内容；停止旧 Worker 后先人工核实并移除
旧 QIR 链接，旧包及用户文件保留。回退仅解除本版本拥有的链接，不杀外部 PID，
不递归清理包目录。任何 GPU 行为改动需要重新物理验收；产品准入仍未建立。
