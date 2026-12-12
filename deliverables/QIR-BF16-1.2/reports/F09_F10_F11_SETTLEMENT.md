# F09/F10/F11 — 融合 / Cache / 显存 / 运行时结算（QIR-BF16-1.2-FINAL）

实验：E0019（受监督）+ 源码级裁决（ComfyUI 0.43.0 b5a4321）

## F09 注意力协同融合（T13）

公开实现已融合：QK-norm+RoPE（ck.rms_rope）、adaLN、门控残差 addcmul_、SwiGLU gate_up（源码
qwen_image21/model.py，XF01 复核）。剩余真实开销实测（E0019）：
- 注意力子图 R0→A7 STRICT：BDU 1.44× / RLG **2.00×**（子图含 QKV GEMM，即"换 attention 内核"的全部子图收益）。
- 布局传播：A7 以 stride 寻址零拷贝直入 (B,H,N,D)（dispatcher guard 保证 stride_d==1）——E0018 零拷贝验证。
- 裁决：T13 = **QUALIFIED（并入 T08/T09 交付，无独立机制）**；无进一步可消除的物化（to_out 输入需 (B,N,C) 布局，
  transpose 后 reshape 为一次必要合并拷贝，两条路径相同）。

## F10 FFN/AdaLN 融合（T14/T15）

- 公开已含 gate_up 单 GEMM + fused act；剩余元素级 silu(g)*u：
  Triton 融合 2.745→1.499ms（**1.83×算子级**，bitwise 73.8%→E2）——但 RLG 块级仅省 ~1.2ms/256ms = **0.5%**。
- AdaLN/残差/门控：公开已融合（源码证据）→ T15 = **NOT_APPLICABLE**。
- torch.compile：**UNSUPPORTED**（E0019：Inductor 子进程异常于 Triton 内核 _fa_fact_fwd，与历史 E5 经验一致，错误留档）。
- 裁决：T14 = NO_SPEEDUP（块级）；算子级融合代码保留于 e0019 脚本供产品后续单独采用。

## F11 Cache / Memory / Runtime / VAE（T16/T17/T18）

- **T16 Exact Prefix Cache**：**NOT_APPLICABLE**——公开实现已内建（model.py:344-359,447-458：prefix_cache_key/
  KVCacheModel/PrefixCacheSlot，t=0 调制 + block-causal 前缀缓存，跨步复用）。无增量可做；正确性依赖
  （timestep/latent/ref 依赖键）公开实现已处理。
- **T17 Memory/Workspace**：块重放稳态天然复用（allocator 稳态）；无瓶颈证据（政策红线：无证据不投入）→ NO_SPEEDUP。
- **T18 HIP Graph**：静态子图（3×GEMM+attention@4096）replay 1.048×（E0019）→ dispatch 开销 ~5% 级。
  块级若全捕获估计 3–7%，但静态形状约束与产品动态 batch/分辨率矩阵成本高 → **小而真，不进 TOP-3**；
  torch.compile 路线 UNSUPPORTED（上）。
- **VAE（F11.4）**：按红线不与 DiT 混跑；本机死亡域 = 满驻留+VAE 边界（S00/H3 三连挂取证）。
  独立小足迹 VAE 算子对照的增量科研价值低于风险 → **NOT_RUN（安全决策，机器风险证据在案）**，
  VAE 排行独立于 DiT 榜单的结论维持 M2 判断。
