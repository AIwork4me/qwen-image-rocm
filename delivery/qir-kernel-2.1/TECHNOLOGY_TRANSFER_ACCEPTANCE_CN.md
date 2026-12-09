# 技术交付验收说明（给孟总）

版本：QIR-KERNEL-2.1 + QIR-CLOSURE-2.2 证据纠错  
结论：**可作为 W7900 参考路径的技术资产使用；尚未取得商品化生产准入。**

## 1. 我现在能够使用什么

- 15 个已测真实 Shape 的 EXACT BF16 GEMM Solution Table（W7900 48GB，冻结
  ROCm/PyTorch 栈）。
- 单帧 Conv3D→Conv2D VAE 特化（T=1，float/RGBA bitwise）。
- 两者组合的 Runtime 集成、四层 Guard、Dedicated Worker、未知 Shape 回退。
- 安装、包完整性检查、环境 Preflight、Runtime/Physical 自检、复现与回退脚本。
- 修正版 Q30 GEMM 研究 Harness（强制 Preflight、CPU Oracle、fail-closed
  Comparator）；它已通过 L2 小尺寸真实 GPU 自检，但**不是**本轮产品准入。

## 2. 我能够获得多少收益

W7900 冻结 BF16 参考路径、GPU pipeline（KSampler+VAE+保存）：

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

\* 2048×2048 不作为宣传：A 另有 323.2156s 记录，顺序/allocator 敏感；
2.507% 的 B+C−D 是估计值。该点需受控复测。以上不是 F0 实测，也不是完整用户
E2E。交互也不是全分辨率近可加：4/8 配置在 0.25s 内，其余为观测性正/负交互。

## 3. 为什么可以信任

- 真实 W7900、固定环境、原始字节数值比对、实际 Dispatch 历史收据、像素/latent
  质量证据、8 配置组合实验、Guard/回退测试、证据 SHA256。
- 已明确撤回旧 NN `1.569×`、`1.68517ms`、错误 EXACT Timing Arm 和未经验证的
  跨库排名；这些没有进入交付 Runtime。
- 当前 EXACT 表的声明范围是“数值验证 + 有性能收益”，不是“全局最优”：6/15 有
  候选枚举，3 个交付 ID 与账本最快不同，9/15 只有 microbench。
- 修正版研究 Harness 的 CPU 测试、Descriptor/Comparator 测试及 L2 小尺寸 GPU
  自检通过；完整真实 Shape 4 级安全执行仍是后续 GPU 任务。

## 4. 我如何集成

```bash
# 包完整性（CPU）
python scripts/health_check.py --mode package --out /tmp/qir21_package.json

# 安装（不启用）
QIR21_PYTHON=/path/to/comfyui/python scripts/install.sh /path/to/ComfyUI

# 环境 preflight（GPU，不启用）
python scripts/health_check.py --mode preflight --out /tmp/qir21_preflight.json

# Dedicated Worker（先设置相同安装目录与产品 Python）
python /opt/qir-kernel-2.1/scripts/worker.py /path/to/ComfyUI --mode stock
# 停止前一进程后，GPU 重新验收时才启动 combined
python /opt/qir-kernel-2.1/scripts/worker.py /path/to/ComfyUI --mode combined

# 自检与回退
python scripts/health_check.py --mode runtime  --out /tmp/qir21_runtime.json
python scripts/health_check.py --mode physical --out /tmp/qir21_physical.json
scripts/rollback.sh /path/to/ComfyUI   # 然后重启 Worker
```

## 5. 如何确保不影响现有产品

默认 OFF；安装与启用分离；专用 Worker；未知 Shape 回退 stock；软件栈/Validator
不匹配拒绝；不现场 Autotune；检测到 QIR2.0 旧节点默认拒绝；安装只管理本包资产，
用户文件/缓存/其它节点不删除；不同版本目录拒绝覆盖；回退仅移除本版拥有的链接。若要
保证进程级全新 stock TunableOp 状态，必须重启 Worker，不能靠热开关。

## 6. 正式商品化还需要什么

1. 孟总真实 F0 源码/Workflow 与 A/B/C/D（`F0_PRODUCT_BASELINE_PENDING`）。
2. RX 7900 XTX 24GB 真机 12 项验收（`TARGET_HARDWARE_PENDING`）。
3. 2048²/24 受控复测与真实 A baseline。
4. BF16 高分辨率 24GB 显存策略、Native Editing、三参考图、OCR、Human Review。
5. 16h 长窗、Worker 恢复、最终产品所有者验收。

**产品准入：`PRODUCT_ADMISSION_NOT_ESTABLISHED`。**

## 2.2.1 工程边界（待 GPU 重新验收）

本版本为 CPU 工程候选。历史 W7900 数值/性能结果仅适用于原已测版本。
安装使用新版本独立目录，不覆盖既有不同内容；停止旧 Worker 后先人工核实并移除
旧 QIR 链接，旧包及用户文件保留。回退仅解除本版本拥有的链接，不杀外部 PID，
不递归清理包目录。任何 GPU 行为改动需要重新物理验收；产品准入仍未建立。
