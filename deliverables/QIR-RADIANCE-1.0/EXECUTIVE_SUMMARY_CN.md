# 一页产品技术摘要（孟总）

日期：2026-12-11

## 直接回答

| # | 问题 | 回答 |
|---:|---|---|
| 1 | 7900 XTX 是否真正运行 Radiance GPU 推理？ | **没有达到引擎级。** GPU 真实可用（R00 全 PASS），libr3d 的 kernel 也能在 gfx1100 上通过 HIP 执行；但 Radiance 引擎在 WSL2 启动时因 `/dev/kfd` 缺失直接 abort，没有完成一次 Qwen-Image 生成。 |
| 2 | 原先 17 个缺失算子解决了多少？ | **源码级 16/17 已被上游 2.9.0 解决**（4 个在 libr3d，12 个在 libgeneric）；最后 1 个 `attn_prefix_self` 的内核已编译进 libr3d、只缺注册，本交付包补上（行表 245→246）。剩余已知源码缺口 **0 个**，但未做引擎级/数值级验证。 |
| 3 | 1024² 首张图多少秒？ | **NOT_RUN**。没有引擎级生成，不能用 R9700 的 10.5 s 或任何理论值代替。 |
| 4 | 2048² 首张图多少秒？ | **NOT_RUN**。未验证 24 GB 是否容纳 2048² 的 KV/activation。 |
| 5 | 热运行 1024²/2048² 多少秒？ | **NOT_RUN**。 |
| 6 | 比标准 ComfyUI 快多少？ | **没有数据，不能比较。** ComfyUI 未在同一 WSL2 + ROCm 7.2.4 环境冻结；Radiance 也未跑通。 |
| 7 | 比优化 ComfyUI 快多少？ | **没有数据。** 不存在两条可比较的执行链。 |
| 8 | 是否存在图像品质退化？ | **NOT_ESTABLISHED。** 没有生成图；不能宣称无退化，也不能宣称退化。 |
| 9 | 显存峰值是多少？ | 引擎级峰值 **NOT_RUN**。已知：容器 16.13 GiB，GPU 24536 MiB，测试前空闲 23354 MiB。 |
| 10 | 哪些技术可以马上迁移？ | **没有 T1（立即产品化）项。** 最值得验证的是 VAE NHWC `conv2d`/`gemm_nt_bias`（T2）和 conditioning K/V 缓存（T3）；都需要独立 A/B 后才能进产品。 |
| 11 | 推荐完整引擎替换还是局部技术迁移？ | **当前推荐局部技术迁移 + 原生 Linux 验证（Decision C）**；完整引擎替换缺乏性能/品质/平台证据。 |

## 三个必须知道的事实

1. **GPU 准入是 PASS，不是 FAIL。**
   - gfx1100 / RX 7900 XTX 被真实识别（无 HSA_OVERRIDE）；
   - HIP 向量加法 max_abs=0；BF16/FP16 GEMM 与 rocBLAS 数值通过；
   - rocBLAS 4096³：BF16 94.39 TFLOPS，FP16 92.24 TFLOPS（WSL2 研究数据，不是产品性能）。

2. **阻塞在 Radiance 的运行时，不在算子。**
   - `core/device/aql.cpp:386` `open("/dev/kfd")` 失败；
   - WSL2 只有 `/dev/dxg`（ROCDXG），不暴露 KFD ioctl；
   - 即使绕过 AQL，libr3d 的 `rad_plugin_open` 还会因读不到 `/sys/class/kfd/.../topology` 返回 -18（DECLINED）。
   - 这是两个独立的 WSL 平台问题，不是“RDNA3 kernel 不会写”。

3. **算子缺口已从 17 降到 0（源码级），但“能不能生成”仍未知。**
   - 上游 2.9.0 新增 libgeneric，把 12 个图像算子做成 gfx9/11/12 通用 device row；
   - libr3d 直接注册了 4 个（attn_dense、conv2d_nhwc、gemm_nt_bias、qk_norm_rope）；
   - `attn_prefix_self` 的内核 `halo_rad_attn_prefix_self` 已在 libr3d.so 中导出，补丁只加 row；
   - 但没有引擎级 dispatch，所以不能把“已注册”说成“已执行”。

## 现在该做什么

**P0（产品前置）**：在原生 Linux + amdgpu 驱动 + RX 7900 XTX 上重跑 G0/G1/G2。
- 预期：`/dev/kfd` 存在后，AQL 可启动；应用本包的 `attn_prefix_self` 补丁后，17/17 有 device row。
- 必须先验证 1024²/20 步能否在 24 GB 内完成；再谈 2048²。

**P1（证据）**：同环境 ComfyUI Baseline A/B、同初始 latent、24 prompts × 3 seeds 品质集。
- 没有这些，不允许对外宣称“比 ComfyUI 快”或“品质无退化”。

**P2（技术）**：优先做 VAE NHWC conv2d / gemm_nt_bias 的独立 kernel A/B（T2），以及 conditioning K/V 缓存（T3）。

## 结论

- **G0 PASS、G1 PASS、G2 BLOCKED、G3 PARTIAL、G4–G5 NOT_RUN、G6 PARTIAL、G7 NOT_RUN。**
- **Decision C — RDNA3/平台移植 + 原生 Linux 验证。**
- 本交付包不包含任何性能或品质的虚假数字。
