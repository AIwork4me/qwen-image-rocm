# 面向孟总的 Radiance 技术转移 PoC（QIR-RADIANCE-0.1）

## 结论先行

**当前不能在 RX 7900 XTX / gfx1100 上落地。** 原因不是调参，而是两个硬缺口：

1. Radiance 的图像生成算子在 `libr3d` 中缺失：`qwenimage21` 插件声明 17 个生成算子，
   `libr3d` 一个都没有（`conv2d_nhwc`、`attn_prefix_self`、`group_norm`、`gate_up` 融合等）。
   这些算子只存在于 `libr4d`（gfx12/RDNA4）与 `libhalo`（gfx1151）中。
2. 本机没有可运行 Radiance 的 Linux 环境：WSL2 未安装、无管理员权限、无 Docker；Radiance
   官方只支持 Linux + ROCm 10.1/7.2。

## 已真实取得的成果

- 锁定 Radiance 源码：`elestril/radiance@be9bcf820d64efac4bb60975dd13c68537d2da58`，
  Apache-2.0，源码包 SHA-256 已记录。
- 解析真实 IQ8R 容器：`RAD1 v2`，`arch_id=qwenimage21`，1067 个张量，272 个 IQ8R 张量
  （TE 144 + DiT 128，13.985 GB），VAE bf16，总计 16.13 GiB。
- **真实执行了 Radiance 的 i8a8 INT8 WMMA 内核**（gfx1100，实卡）：代码对象含 176 条
  `v_wmma_i32_16x16x16_iu8`，196 次 dispatch，200/200 输出与参考逐位一致；实测 43.7–61.3 TOPS
  （1024²），49.8–57.0 TOPS（2048²）。
- 确认 Qwen-Image VAE 在上游已经是 Conv2D 图（`conv2d_nhwc`），此前的 Conv3D→Conv2D 优化
  在本模型上没有新增空间。
- 静态显存账：16.13 GiB 权重；引擎 README 的 8192-token 单卡预算为 29.7 GiB。按此折算，
  1024²（4096 token）约 24–25 GiB，处于 24 GB 临界；2048²（16384 token）约 45 GiB，装不下。
  把 TE（约 7.66 GiB）移出 GPU 后 1024² 可降到约 17 GiB，但 2048² 仍约 38 GiB；Radiance 目前
  没有外部 conditioning / TE 不驻留的接口。

## 给孟总的两条路

- **路线 A（推荐，若目标仍是 Radiance）**：改用 RDNA4 32 GB（R9700）+ 原生 Linux。厂商数据为
  1024² 20 步约 10.5 s、2048² 40 步约 61 s（双卡），但必须独立复核，且 Qwen-Image 2.1 是
  研究许可、非商用。
- **路线 B（若必须用 7900 XTX 24 GB）**：需要先投入一个独立的 gfx1100 图像算子移植项目
  （17 个算子 + 外部 conditioning + TE offload），再谈性能；这不是本 PoC 能承担的改动量。

## 商业边界

Qwen-Image 2.1 及其 IQ8R 衍生容器均为 Qwen 研究许可（非商用）。在取得 Qwen 商业授权前，
不得对外声明可商用。IQ8R 也不是 Contract E，不能用“BF16 无损”描述。
