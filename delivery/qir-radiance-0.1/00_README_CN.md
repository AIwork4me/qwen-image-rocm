# QIR-RADIANCE-0.1 交付包

本包只包含可核对的事实与最小资产，不包含模型权重，也不包含未经验证的“加速”声明。

- 固定版本：`elestril/radiance@be9bcf82`，ABI 43，Apache-2.0。
- 模型：`StillDeadcode/radiance-qwen-image-2.1-iq8r@6f3ec954`，16.13 GiB，Qwen 研究许可（非商用）。
- 结论：gfx1100（RX 7900 XTX 24 GB）当前不可运行 Qwen-Image 2.1：`libr3d` 缺少 17 个图像生成算子；
  本机也没有 Linux/WSL2 运行环境。
- 已取得：真实 gfx1100 i8a8 INT8 WMMA 内核证据与 43.7–61.3 TOPS 实测；真实容器解析；
  ComfyUI BF16 基线。
- 入口：`02_QUICKSTART_CN.md` 仅适用于 Linux + RDNA4（gfx1201）或已移植 gfx1100 算子的构建。
