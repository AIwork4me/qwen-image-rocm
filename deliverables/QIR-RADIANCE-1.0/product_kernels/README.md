# product_kernels

本目录**不包含**已产品化的 kernel。原因：没有任何一项完成独立 A/B 与品质验证（R08）。

候选（全部 T2/T3，未实测）：

1. `halo_conv2d_nhwc.hip`（VAE NHWC 隐式 GEMM）；
2. `halo_gemm_nt_bias.hip`（VAE 1×1 linear）；
3. `gen_image.hip` 的 `ln_mod` / `ln_mod_quant` 融合；
4. `halo_attn_gen.hip` 的 `attn_prefix_self` + conditioning KV cache。

提取要求：
- 保留 Apache-2.0 头与 NOTICE；
- 独立 .so / HIP op，不依赖 Radiance AQL 运行时；
- CPU/GPU 数值对照；
- 与现有 MIOpen/ComfyUI 路径同张量 A/B；
- 端到端图像品质对照；
- 失败可回滚。

在这些完成前，不建议把任何 kernel 放入产品。
