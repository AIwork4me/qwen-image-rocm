# B01.1 — 真实模型结构核查（Qwen-Image-2.1 BF16）

日期：2026-12-12 | 方法：直接解析 safetensors 头（零猜测） | 证据：`~/qir/bf16/evidence/B01/dit_structure.json`

## DiT（qwen_image_2.1_bf16.safetensors，265 张量，14,230,249,472 B ≈ 13.25 GiB）

| 项 | 实测值 | 说明 |
|---|---|---|
| transformer_blocks | **32**（0–31） | 与孟总历史资料一致；K03「36 层」证伪（36=TE 层数） |
| 每块张量 | 8 个 | to_q/to_k/to_v/to_out.0 + norm_q/norm_k + img_mlp.gate_up/out |
| hidden_size | 4096 | 全部投影 [4096,4096] |
| Q/K/V 投影 | **分离**，各 [4096,4096] | 无合并 QKV 权重（融合 QKV 需运行时 pack——B07 研究点） |
| 头配置 | **Q=K=V=32 头 × head_dim 128** | norm_q/norm_k 为逐头 RMSNorm [128]；**DiT 无 GQA**（K03「k/v 1024、8 KV 头」假设错误，那是 TE Qwen3-VL 的结构） |
| FFN | gate_up [24576,4096]（融合，中间 12288）+ out [4096,12288] | SwiGLU 型 |
| 文本流 | txt_in.in_layer/out_layer [4096,4096] + text_norm [4096]；**无 txt_mlp** | 联合注意力（txt+img 拼接）；MLP 仅作用于图像 token |
| 调制 | modulation.1 [16384,4096]（全图仅 1 个） | 全局 AdaLN（语义待 forward 验证） |
| 时间嵌入 | timestep_embedder linear_1 [4096,256] → linear_2 [4096,4096] | 频域 256 |
| 输入/输出 | img_in [4096,64] / proj_out [64,4096] | latent 通道 64（Wan 型 VAE） |

## 每步 GEMM 结构推导（待 B01.2 census 实测确认）

- 注意力投影（joint seq M = txt+img）：4 × [M,4096]×[4096,4096] × 32 块 = 128 次/步
- FFN（仅 img token M_img）：gate_up [M_img,4096→24576] + out [M_img,12288→4096] × 32 块 = 64 次/步
- 历史形状交叉验证：E1 实测 M=8160 gate_up ↔ 1920×1088 图像 token (120×68=8160) **精确吻合**（MLP 仅图像 token 的直接证据）

## VAE（qwen_image_2.1_vae_bf16.safetensors，238 张量，675,509,688 B）

Wan 型 3D causal VAE（ComfyUI 加载日志 "WanVAE"），z_dim 64，细节留待 B10 专项。

## 对后续阶段的影响

1. K03 的 FLOP 归因（基于 36 层/GQA/6144 QKV）不可继承 → B01.3 重新归因。
2. 无合并 QKV 权重 → F01「QKV Projection Packing」有真实优化对象（3×[4096,4096]→[12288,4096] pack，一次 GEMM 3 次 dispatch）。
3. DiT 全秩 KV → KV cache 规模按 32 头计算（前缀缓存量比 GQA 假设大 4×）。
4. MLP 仅图像 token → 2048² 时 FFN M=16384（E1 M=16384 吻合）。
