# F12 — 真实 DiT Block 重放最终报告（QIR-BF16-1.2-FINAL）

日期：2026-12-12　实验：E0018（受监督，48s/轮 ×2）+ E0020（F13 五进程确认）

## 方法学（数据等级 D2+：真实权重 + 冻结激活）

- 权重：`qwen_image_2.1_bf16.safetensors` `transformer_blocks.0.*` 8 张量（416MiB）安全分片读取
  （safetensors 头偏移直读，**绝不实例化模型**），全程显存峰值 ~3.5GiB（research-8g 域内）。
- R0 数学：ComfyUI 0.43.0 公开单 Block eager 路径逐算子复刻（LN×(1+s) adaLN / 3 独立 QKV Linear /
  ZeroCenteredRMSNorm fp32 / rope 公开公式含 pe.transpose 布局 / attention / to_out / addcmul 门控残差 /
  gate_up+SwiGLU / down / addcmul）。融合算子（ck.*）的 eager 等价数学即源码 in_training 分支。
- 激活：冻结确认种子 20261212（x ~ randn×0.5，mod ~ randn×0.1 / tanh(randn×0.5)）。
- 计时边界：整块 forward（HIP Event，warmup 4 + 12 样本；A7 路径零拷贝 transpose 视图）。

## 块级主表（E0018 第二轮 = 零拷贝修正后）

| 工作点 | R0 公开 | R2a STRICT | R2b PERF | R3 packed | R6a | R6b |
|---|---:|---:|---:|---:|---:|---:|
| BDU1024 (M=4096) | 31.0ms | 27.3 (**1.14×**) | 27.9 (1.11×) | 31.4 (0.99×) | 27.4 (1.13×) | 27.4 (1.13×) |
| UPL1920 (M=8160) | 81.1ms | 63.8 (**1.27×**) | 63.8 (1.27×) | 81.0 (1.00×) | 64.4 (1.26×) | 63.8 (1.27×) |
| BDAportrait (M=12288) | 156.6ms | 113.3 (**1.38×**) | 109.1 (1.43×) | 157.2 (1.00×) | 113.8 (1.38×) | 109.0 (1.44×) |
| RLG2752 (M=16512) | 256.3ms | 167.9 (**1.53×**) | 161.9 (1.58×) | 257.9 (0.99×) | 167.5 (1.53×) | 164.9 (1.55×) |

结构解读：块内注意力占比（R0 口径）≈ 1−1/加速比 修正后约 28%（1024²）→ 35%（RLG）——注意力换 A7 后
GEMM（rocBLAS 已最优）成为剩余主体，故块级加速 < 算子级 2.3–2.6×。

## 数值（vs R0 块输出）

- R2/R6（A7 系）：bitwise ~8%，rel2 1.7–2.1e-2，零 NaN —— **E2**（合法 bf16 实现差异的块级传播；
  算子级双方 vs fp32 oracle 同为 ~2.3e-3）。
- R3（packed）：bitwise ~41%，rel2 4.0–4.9e-3 —— E2。
- STRICT vs v1 逐位 100%（算子级，E0015 复验）——"STRICT" 语义相对本项目 v1，非相对公开参考。

## Leave-one-out（组合归因）

唯一有效成分 = attention 内核替换。packed 在所有组合中 Δ≈0（GEMM 级收益被块级稀释且大 M 为负）；
无重复归因风险（单机制）。**最佳组合 = A7 单件**（STRICT 或 PERF），组合不产生超额收益。

## 峰值显存

R0/R2 同域（~3.5GiB 峰值，workspace 0 追加）；R3/R6 需 +96MiB/块 打包权重驻留（稳态）。
