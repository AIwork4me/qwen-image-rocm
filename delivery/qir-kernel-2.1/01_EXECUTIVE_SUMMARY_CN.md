# 给孟总的执行摘要（QIR-KERNEL-2.1 / QIR-CLOSURE-2.2）

## 1. 现在可以使用什么

- EXACT BF16 GEMM：15 个已测真实 Shape，W7900 48GB 参考路径，历史数值证据为
  原始字节 bitwise；生产默认 **OFF**。
- 单帧 Conv3D→Conv2D VAE：T=1/kernel_t=1/padding_t=0 数学等价特化；历史 VAE
  float/RGBA（含 Alpha）bitwise。
- 组合优化、四层 Runtime Guard、Dedicated Worker、未知 Shape stock fallback、
  安装/健康检查/复现/回退工具。
- Q30 修正版 GEMM Harness 已通过 L2 小尺寸 TN/NN 真实 GPU 自检；完整真实 Shape
  重赛仍属于后续 `QIR-GPU-REQUAL-1.0`，不是本轮产品准入。

## 2. 真实收益（W7900 冻结 BF16 参考路径）

| Resolution | Steps | Baseline | Combined | Reduction | Quality |
|---|---:|---:|---:|---:|---|
| 1024x1024 | 24 | 38.7566s | 32.3872s | 16.434% | 像素/latent exact |
| 1024x1024 | 40 | 63.9391s | 53.3598s | 16.546% | 像素/latent exact |
| 1536x1152 | 24 | 75.8565s | 66.4619s | 12.385% | 像素/latent exact |
| 1920x1088 | 24 | 96.4021s | 86.1391s | 10.646% | 像素/latent exact |
| 2048x1536 | 24 | 172.5267s | 161.8582s | 6.184% | 像素/latent exact |
| 1536x2048 | 24 | 172.5312s | 159.7953s | 7.382% | 像素/latent exact |
| 2752x1536 | 24 | 279.1725s | 265.9081s | 4.751% | 像素/latent exact |
| 2048x2048 | 24 | 319.8335s* | 273.7837s | 14.398%* | 像素/latent exact |

\* **2048×2048 不作为产品收益**：A 有 323.2156s / 319.8335s 两份记录，存在
顺序/allocator 敏感性；B+C−D=280.8242s 的重构 baseline 只是估计。该点状态为
`NOT_ESTABLISHED_CONTROLLED_REMEASUREMENT_REQUIRED`，需受控复测。

以上为 W7900 GPU pipeline（KSampler+VAE+保存）结果，不是孟总真实 F0 的端到端
收益，也不是完整用户 E2E。交互不是所有分辨率都“近可加”：仅 4/8 配置在
0.25s 内；逐配置见 `COMPOSITION_INTERACTION_ANALYSIS.md`。

## 3. 为什么可以信任

- 真实 W7900 + 固定 ROCm/PyTorch 栈 + 原始字节 Hash；15 个 Shape 有历史 bitwise
  收据，8 个组合配置像素/latent exact。
- 当前 EXACT 表只声明“经过数值验证且有性能收益的 Solution Table”，**不声明**
  15 个 Shape 已穷举所有候选并全局最优：6/15 有逐 Shape 枚举，其中 3 个交付 ID
  与账本最快不同；9/15 只有后续 microbench。
- Q30 旧 NN `1.569×`、旧 `1.68517ms`、误用 `algo_standard` 的 EXACT Timing Arm
  已明确撤回；撤回项没有进入交付 Runtime。
- 修正版 Harness 强制 Preflight、统一 Descriptor、Checked Size Accounting、
  fail-closed Comparator；相关 CPU 测试与 L2 小尺寸 GPU 自检通过，但完整
  L3/L4 真实 Shape 资格仍需后续任务。
- 证据清单与 Hash：`reports/qir-closure-2.2/HISTORICAL_EVIDENCE_MANIFEST.json`。

## 4. 如何集成

```bash
# 1) 包完整性/证据引用（无需 GPU）
python scripts/health_check.py --mode package --out /tmp/qir21_package.json

# 2) 安装（不启用）
QIR21_PYTHON=/path/to/comfyui/python scripts/install.sh /path/to/ComfyUI

# 3) 环境 Preflight（需要 GPU，不启用）
python scripts/health_check.py --mode preflight --out /tmp/qir21_preflight.json

# 4) Stock 基线 / 启用（必须 Dedicated Worker）
QIR21_EXACT_GEMM=off QIR21_VAE_CONV2D=off python main.py --port 8188
QIR21_EXACT_GEMM=on  QIR21_VAE_CONV2D=on  python main.py --port 8188

# 5) Runtime / Physical operator 自检
python scripts/health_check.py --mode runtime  --out /tmp/qir21_runtime.json
python scripts/health_check.py --mode physical --out /tmp/qir21_physical.json

# 6) 回退后重启 Worker
scripts/rollback.sh /path/to/ComfyUI
```

## 5. 如何不影响现有产品

默认 OFF；安装与启用分离；专用 Worker；未知 Shape 回退 stock；Validator/VRAM
不匹配拒绝；不现场 Autotune；检测到 QIR2.0 旧节点默认安全拒绝；只管理本交付包
自有文件，用户文件/缓存/其它节点不删除；支持回退，但 TunableOp 进程状态要求
重启 Worker 才能保证全新 stock。

## 6. 正式商品化还需要什么

- 孟总真实 F0 源码与 Workflow（当前 `F0_PRODUCT_BASELINE_PENDING`）；
- RX 7900 XTX 24GB 真机重新选型、显存与稳定性验收（`TARGET_HARDWARE_PENDING`）；
- 2048²/24 受控复测与实际 A baseline；
- Native Editing / 三参考图 / OCR / Human Review；
- 16h 长窗与产品所有者验收。

**当前产品准入：`PRODUCT_ADMISSION_NOT_ESTABLISHED`。生产默认未改变。**
