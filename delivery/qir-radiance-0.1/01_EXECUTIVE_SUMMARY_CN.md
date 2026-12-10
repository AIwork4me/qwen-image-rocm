# 执行摘要

**路径不成立（针对 RX 7900 XTX / gfx1100 / 24 GB 当前形态）。**

1. Radiance 的 Qwen-Image 2.1 插件需要 17 个生成算子，`libr3d` 中为 0；这些算子只在 RDNA4 的
   `libr4d`、gfx1151 的 `libhalo` 和 CPU 的 `libavx` 中。
2. 本机无法运行 Radiance：WSL2 未安装，无管理员权限，无 Docker；Radiance 仅支持 Linux。
3. INT8 WMMA 本身是真的：gfx1100 上 176 条 WMMA 指令、196 次 dispatch、200/200 逐位一致；
   但 43.7–61.3 TOPS 低于此前 BF16 stock GEMM（约 94.7 TFLOPS），不能据此宣称 1.5×。
4. 24 GB 显存：2048² 静态估算约 45 GiB，装不下；1024² 约 24–25 GiB，处于临界，不能保证。
5. IQ8R 品质：厂商 32.6 dB（对自家 BF16，R9700），本机 0 张实测；不能称“无损”。
6. 建议：**NO-GO（gfx1100/24GB 原方案）**。若坚持 Radiance，改 RDNA4 32 GB + Linux 重新立项；
   若坚持 7900 XTX，先立 17 算子移植专项，再谈性能与商品化。
