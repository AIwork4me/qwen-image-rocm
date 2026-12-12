# AQ09 — A7 v2 独立产品候选（QIR-BF16-1.2-M2）

**日期**: 2026-12-12　**交付**: `product/attention/a7_v2/`（完整独立包，可单独分发）

## 1. 包内容（全部真实可用，非占位）

| 文件 | 状态 |
|---|---|
| `triton_fa_factorial.py` | 内核（三因子 constexpr；E0012 后含 D 维连续性 guard） |
| `dispatcher.py` | Qualified Shape Dispatcher：dtype/batch/dim/mask/layout/版本/显存/注册表 Guard 链 + 回退 + 留痕；默认关（QIR_A7V2_ENABLED） |
| `tuning_registry.json` | 4 真实工作点 + 不支持配置清单 + 尾块覆盖证据链 |
| `qualification_manifest.json` | 准入清单（组件 ID→默认启用 FALSE 全链） |
| `validate.py` | 验证套件（正确性 + 尾块 + 工作点 + dispatcher 守卫演示） |
| `test_tail.py` / `test_numerics.py` | 尾块/数值专项（AQ07/AQ06 协议子集） |
| `benchmark.py` | 性能复测（HIP Event 逐样本） |
| `integration_example.py` | 最小侵入集成示例（PT02 模式） |
| `README_CN.md` / `LICENSE` / `NOTICE` | 文档与许可 |

## 2. 双变体（任务书要求的 PERF/STRICT 并存，真实存在）

| 变体 | 配置 | RLG2752 | 数值 |
|---|---|---:|---|
| `a7_v2_perf` | E+M+P (T7) | 72.74ms（配对 1.668× vs v1） | E2（vs v1 差 0.13% 位） |
| **`a7_v2_strict`** | 仅 P (T4) | 81.51ms | **与 v1 逐位相同**（−32.5%） |

## 3. 接口能力（对照任务书 AQ09 清单）

保持 BF16 ✓｜Shape Guard ✓｜Layout Guard ✓（E0012 缺陷后含 D 维连续性）｜Mask Guard ✓
（非因果无语义 mask 唯一启用域）｜版本检测 ✓（triton≥3.9）｜Workspace 检查 ✓（0 MiB）
｜已验证配置选择 ✓（注册表）｜原路径回退 ✓（fallback 参数 + 留痕）｜输出命中内核 ✓
（info dict）｜拒绝原因 ✓（reasons 列表）｜独立启停 ✓（环境变量，默认 FALSE）

## 4. 未达成项（如实）

- Native Linux 正式准入 NOT_RUN → **默认启用维持 FALSE**（release/native_linux/ 套件已备）；
- 完整图像品质 NOT_RUN（需孟总产品 A/B，N03/N04 流程）；
- F0 行为参考不可得 → E0/E1 未达成（E2 + STRICT 逐位-v1 为当前最强锚）。

## 5. 裁决

```
AQ09_PACKAGING_GATE = PASS（独立安装/验证/回滚链路真实可用）
PRODUCTION_DEFAULT_ENABLE = FALSE（维持至 Native Linux 验收完成）
```
