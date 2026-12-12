# XF01 — S07 QKV/RoPE/布局协作融合：源码分析（QIR-BF16-1.2-M2）

**日期**: 2026-12-12　**对象**: 产品等价实现 `comfy/ldm/qwen_image21/model.py`（ComfyUI 0.43.0，孟总 F0 只换 attention 调用）　**性质**: CPU-only 源码分析（GPU 组合验证待 AQ 线闭环后按安全预检执行）

## 1. 产品现状盘点（真实张量生命周期）

```
x (B,N,4096) bf16
  → _modulated_norm: ck.adaln（LayerNorm×(1+s)，已融合，prefix/t 双 scale 两段）
  → to_q / to_k / to_v：三个独立 Linear（4096→4096，无 bias）   ← F01 机会
  → view (B,N,H,D)；(B,N,H,D) 全程免转置（上游已优化）
  → 推理快路径：ck.rms_rope(q,k,pe,scale)（QK-norm+RoPE 已融合）  ← F04 上游已做
  → AttentionTensorContainer 包装（惰性布局）
  → attn_fn：block_causal（参考段）/ prefix_cached（目标段全注意力） ← A7 v2 适用点=目标段
  → to_out Linear
  → _gated_residual: addcmul_ 原位（门控残差已融合）
  → img_norm2 + ck.adaln
  → SwiGLU FFN：gate_up 单 GEMM（已融合）+ linear_input_act("swiglu") + out GEMM
```

## 2. 融合候选裁决（F01–F10）

| 候选 | 产品现状 | 裁决 |
|---|---|---|
| F01 packed QKV projection | **三个独立 GEMM，同一输入 x 读 3 遍** | **真实机会**：权重无损拼接 [3·4096, 4096]（一次性 prepack），单 GEMM N=12288，激活读 1 遍。RLG2752 (N=16512) 时 3×(16512×4096×4096) → 1×(16512×4096×12288)，GEMM 效率与 L2 复用双收益。输出 view 拆分零拷贝。**数值**：行拼接不改变各列 GEMM 的归约顺序 → E1 级（待逐位验证） |
| F02 共享输入复用 | 同上（F01 的另一面） | 并入 F01 |
| F03 GEMM epilogue 布局 | (B,N,H,D) 全程已免转置 | 上游已做，无余量 |
| F04 QK Norm + RoPE | `ck.rms_rope` 已融合 | **上游已做**——不得重复优化（任务书红线） |
| F05 RoPE + KV store | prefix cache 在 attn_fn 层（QwenImage21Cache） | 依赖孟总 cache 实现（私有）；RESEARCH_ONLY |
| F06 QKV 布局传播 | Container 惰性布局 + 免转置 | 上游已做；A7 内核以 stride 寻址兼容 (B,N,H,D) 非连续视图（AQ06 布局专项验证） |
| F07 安全张量视图 | Container 已实现 | 上游已做 |
| F08 attention 输出 + to_out | 分离（attention 写 O → GEMM） | epilogue 融合需改内核（A7 输出直接喂 GEMM 的 NT 布局）——RESEARCH_ONLY，收益预估小 |
| F09 projection + residual | addcmul_ 已原位融合 | 上游已做 |
| F10 冗余物化消除 | rms_rope 输出 → Container → attn_fn 之间无显式拷贝（快路径）；patches 路径有 4 次 transpose+contiguous（产品不走） | 快路径无余量 |

**结论：QKV 子图的真实剩余机会 = F01（packed QKV）+ 5 个 GEMM 的逐 Shape 调优（S04 TunableOp/hipBLASLt 路线）+ A7 v2 attention 本体。** 其余融合项已被上游 ComfyUI 吸收，重复优化违反任务书"不重复优化已消除的拷贝"红线。

## 3. A7 v2 与产品调用链的对接验证点（GPU 阶段）

1. **布局**：产品 q/k/v 为 (B,N,H,D) 连续 → attention 需 (B,H,N,D)。A7 以 stride 寻址，
   (B,N,H,D) 下 stride_qh=1? 否——(B,N,H,D) 的 head stride = D，seq stride = H·D。
   A7 wrapper 接受任意 2D+ stride（q.stride(1), q.stride(2) 传入）→ **直接兼容，零拷贝**
   （AQ06 布局专项已覆盖非连续 stride 验证）。
2. **mask 语义**：目标段 = 全注意力（prefix_cached_attention 内 prefix KV 拼接后无 mask）
   → A7 适用 ✓；参考段 block-causal → dispatcher 回退原路径 ✓（AQ07 边界已写入）。
3. **数值边界**：产品 fp16 有 clamp_（bf16 无此路径）——A7 bf16 输出无 clamp 需求。

## 4. 下一步（GPU 阶段，安全预检后）

- F01 packed QKV 基准：3×Linear vs 1×packed（D2 真实 N∈{4096,8160,12288,16512}，
  TunableOp 热库 + 默认 rocBLAS 双臂）+ 逐位对照（E1 验证）。
- QKV 全子图 e2e：adaln → [F01] → rms_rope → A7 v2 → to_out 的组合计时
  （对照产品逐步基线），峰值显存记录。

```
XF01_SOURCE_ANALYSIS = COMPLETE（GPU 组合验证 PENDING，排期于 AQ 线闭环后）
```
