# K07/K08 — Quality-Preserving Optimization: Decision & Evidence

日期：2026-12-11/12（Asia/Shanghai）

## 1. 候选技术逐项裁决（依据 K03 归因 + K04 数值门禁）

| 方向 | 裁决 | 证据 |
|---|---|---|
| AQL/kernarg/signal Runtime 微优化 | **不做** | K03 §2：host 小间隙 0.06–0.41%，提交管道饱和 — Runtime 不是瓶颈，优化上限≈0 |
| 进一步算子融合（ln_mod+quant、qk+rope、had+quant 已融合） | **不做** | 融合边界已接近该引擎设计极限；改动 kernel 边界需重做数值验证（K04 门禁），通宵窗口内无法安全完成 |
| GEMM tile/映射/LDS 调优 | **不做（本轮）** | 无 per-kernel GPU 计时（rocprof 不可用），盲调无法归因；引擎已带 per-arch tune cache |
| 重复计算缓存（timestep/调制向量） | **考察后放弃** | census 显示 timestep/rmsnorm/gemv 类仅 ~25 次/图（0.2%），收益天花板可忽略 |
| VAE tiling / 分辨率 / 步数类"优化" | **禁止** | 任务书红线（改变数学语义或输出） |
| Resizable BAR 开启 | **产品建议（非本轮）** | 引擎警告 kernarg 走 pinned host；BIOS 级改动需用户执行且影响其他负载，超出授权 |
| 原生 Linux 迁移 | **产品建议（非本轮）** | SDMA copy lane、KFD event waits、rocprof 全部恢复 — 见 R08/K11 |

## 2. 结论（负面结果，按 §10.1 保留）

**本轮未合入任何新的 Kernel/Runtime 优化为默认路径。** R1 = R0（无变化）。原因不是尝试失败，而是归因证据表明：
1. 引擎在 WSL2 环境下已达 GPU 执行受限状态（非 launch/等待受限）；
2. GEMM 有效吞吐 ≈ int8 峰值的 40%（扣除非 GEMM 后 60–70%），与上游调优深度一致（K06 朴素 kernel 仅 15–24 TOPS 的对照说明 tiled kernel 已高度优化）；
3. 剩余理论空间（非 GEMM kernel 时间份额）需要 per-kernel 计时与多轮 A/B，在"品质保持 + 数值验证"门禁下无法在单夜安全交付。

## 3. K08 高分辨率专项（2048²）

- 2048²/25 的 135.9s denoise 中，attention FLOP 占 41%（4.07/9.84 PFLOP），GEMM 59% — **慢是模型固有复杂度**（tokens×3.85、attention 二次项×14.9），不是实现低效（两分辨率有效吞吐 76 vs 72 TOPS 几乎一致）。
- 在不改变数学语义的前提下，2048² 无已识别的可交付优化。加速路径只有：(a) 原生 Linux 环境；(b) 更高带宽硬件；(c) 改变模型/采样语义（被任务书禁止）。
- 挑战目标 1.2–1.5×：**未达成，且证据表明在当前引擎+环境下不存在品质保持的实现路径**。

## 4. 对孟总的产品建议（可操作项）

1. **BIOS 开启 Resizable BAR + Above 4G Decoding**（零代码，一次配置）：恢复 kernarg 直写 VRAM 路径，launch 余量增大（对本负载实测非主导，但对 TE/小 kernel 密集阶段有益）。
2. **原生 Linux 部署**（KFD 完整栈）：恢复 driver event waits（替代信号轮询，降 CPU 占用）与 SDMA copy lane（替代 copy kernel，2048² VAE/权重搬运受益）。
3. 若接受量化路径差异：**IQ8R（group256/fwht128）与 int8_convrot 同族**，ComfyUI int8 是最接近的实用对照（K02 C1）。
