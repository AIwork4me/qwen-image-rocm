# QIR-RADIANCE-0.1 最终报告（面向孟总）

**不成立——CPU OpenVINO + Radiance IQ8R + INT8 WMMA + 优化 VAE 这条目标架构，在当前 Radiance
版本（`be9bcf82`）和 RX 7900 XTX / gfx1100 上无法按 GPU 原生方式跑通：Qwen-Image 2.1 所需的 17 个
图像生成算子在 `libr3d` 中一个都没有，只能退回 `libavx`（CPU）执行；本机又没有可运行 Radiance 的
Linux/WSL2，因此第一张图、1024²/2048² 的真实秒数、相对 ComfyUI 的加速比和 IQ8R 品质都无法取得；
按引擎自己的单卡预算折算，2048² 在 24 GB 单卡上约需 45 GiB，1024² 也已到 24–25 GiB 的临界，
原方案不可行。**

---

## A. PoC 结果

| Task | 状态 | 实际结果 | 证据 |
|---|---|---|---|
| RD00 源码/格式/许可 | 完成（静态） | Radiance `be9bcf82` 锁定；真实 IQ8R 容器可解析；`libr3d` 缺 17 个图像算子；Apache-2.0 + Qwen 研究许可 | `campaign/qir-radiance-0.1/rd00/` |
| RD00 环境 | 阻塞 | Windows 11、无 WSL2、无管理员、无 Docker；Radiance 仅 Linux | `rd00/ENVIRONMENT_PROBE.json` |
| RD01 第一张图 | 未尝试 | 无 Linux 运行环境；gfx1100 无原生图像算子（17 个走 CPU libavx），未测 | `rd01/FIRST_IMAGE_RECEIPT.json` |
| RD01 INT8 WMMA | **真实（内核级）** | 176 条 `v_wmma_i32_16x16x16_iu8`；196 次 dispatch；200/200 输出逐位一致；43.7–61.3 TOPS | `rd01/INT8_WMMA_ISA_EVIDENCE.md` |
| RD02 外部 Conditioning | 未执行 | 无注入入口；TE 在图中，prefix KV 由 DiT 计算；需引擎补丁 | `rd02/` |
| RD03 OpenVINO 混合 | 未执行 | OpenVINO 未安装；无 F0 适配器 | `rd03/` |
| RD04 VAE | 已优化（上游） | Qwen-Image 2.1 VAE 本来就是 Conv2D 图；gfx1100 无 `conv2d_nhwc` 行 | `rd04/` |
| RD05 性能 | 仅基线 | ComfyUI BF16：1024²/24 步 46.7–61.1 s；2048²/40 步 355.5 s；无 Radiance 同机成绩 | `rd05/` |
| RD06 品质 | 无法判定 | 本地 0 张；厂商 32.6 dB（对自家 BF16，R9700），不可当成本轮结果 | `rd06/` |
| RD07 24 GB 显存 | 静态不可行（2048²） | 1024² 约 24–25 GiB（临界）；2048² 约 45 GiB；TE 不驻留后 1024² 约 17 GiB、2048² 仍约 38 GiB | `rd07/` |
| RD08 Kernel 审计 | 有界完成 | i8a8 内核受复用限制；旧 QIR kernel 只能复用 intrinsic 与 i32 精确群律 | `rd08/` |
| RD09 技术转移 | 证据包 + 阻塞报告 | 无可运行混合入口；提供 Linux quickstart 与集成契约草案 | `delivery/qir-radiance-0.1/` |

## B. 性能

| Engine | Precision | Resolution | Steps | DiT | VAE | E2E | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|
| ComfyUI Stock | BF16 | 1024² | 24 | — | — | 46.7–61.1 s（冷，含加载） | 未稳定采样 |
| ComfyUI Stock | BF16 | 2048² | 40 | — | — | 355.5 s（冷，含加载） | 22.42 GiB（历史修正值） |
| Radiance Stock | IQ8R | 1024² | 20 | 未执行 | 未执行 | 未执行 | — |
| Radiance Hybrid | IQ8R | 1024² | 20 | 未执行 | 未执行 | 未执行 | — |
| Radiance | IQ8R | 2048² | 40 | 未执行 | 未执行 | 未执行 | — |

内核级实测（仅 GEMM，不是 E2E）：1024² 每步 1.133 s（20 步 22.7 s）；2048² 每步 4.19 s
（40 步 167.6 s）。这低于此前同卡 BF16 stock GEMM 的约 94.7 TFLOPS，不能支持“1.5×/2×”的结论。

## C. 品质

| 项 | BF16 Reference | IQ8R | Hybrid |
|---|---|---|---|
| 像素/浮点 | 未测（本轮无 Radiance 图） | 未测 | 未测 |
| PSNR | — | 厂商 32.6 dB（单卡）/34.1（双卡） | — |
| SSIM/LPIPS/OCR | — | 未测 | — |
| 真实图像缺陷 | — | 无本地样本 | — |

IQ8R 是 W8A8 + Hadamard 旋转，不属于 Contract E；不得称“BF16 无损”。厂商 PSNR 是跨设备声明，
不是本轮测量，也不能替代 12 张固定任务的量化质量筛查。

## D. 实际 Kernel

- **是否实际执行 INT8 WMMA？** 内核级是：Radiance 自己的 `r3d_gemm_i8a8.hip` 在 gfx1100 上发出
  176 条 `v_wmma_i32_16x16x16_iu8`，200/200 输出与参考逐位一致。引擎级不是：gfx1100 没有原生
  图像图，17 个算子只能走 CPU libavx。
- **哪些算子用 INT8？** 容器中 TE/DiT 的线性层（272 个 IQ8R 张量，13.985 GB）；VAE、vision、
  embedding、`txt_in`/`img_in` 等仍为 bf16。
- **哪些仍是 BF16？** 上述小线性、VAE、vision tower、norm、采样器。
- **最大瓶颈？** 不是 GEMM 指令，而是 17 个图像算子缺失；其次才是 i8a8 内核的权重/激活复用不足
  （43.7–61.3 TOPS）。
- **是否值得复用 QIR-KERNEL-1.1？** 只能复用 `v_wmma_i32_16x16x16_iu8` 与 i32 精确群律；
  LDS 布局（XOR vs pitch 33）、旋转（ConvRot vs FWHT128）、scale 组织都不同，不能直接移植。

## E. 显存

- 去掉 GPU TE 可省约 **7.66 GiB**（TE IQ8R 6.50 + TE bf16 1.16）；含 vision 共 8.73 GiB。
- IQ8R 容器实际驻留：**16.13 GiB**（其中 IQ8R 13.02 GiB + bf16 3.11 GiB）。
- 2048² 单卡 24 GB：**不可行**（静态约 45 GiB）；TE 不驻留后仍约 38 GiB。1024² 约 24–25 GiB，
  处于临界；TE 不驻留后可降到约 17 GiB。以上是 GPU 原生布局；若 17 个算子退回 CPU 导致
  attention/KV 也驻留主机内存，显存可能下降，但这不是目标架构且未实测。
  但 Radiance 没有该接口。
- 是否用 shared memory、VAE 是否成为新峰值、是否有 reload：**未测**（没有引擎运行）。

## F. 技术转移

- 固定版本：`elestril/radiance@be9bcf82`，ABI 43；模型
  `StillDeadcode/radiance-qwen-image-2.1-iq8r@6f3ec954`。
- 已交付：真实容器解析、17 算子缺口清单、gfx1100 INT8 WMMA 证据、ComfyUI 基线、Linux quickstart、
  外部 conditioning 契约草案（`delivery/qir-radiance-0.1/`）。
- 未交付：可运行的混合入口（因为不存在可运行路径）；Native Linux 验收
  `NATIVE_LINUX_QUALIFICATION_PENDING`；F0 集成 `NOT_STARTED`。

## G. Go / No-go

**NO-GO（针对 gfx1100 + 24 GB 的原方案）。**

- 若目标仍是 Radiance：改为 **RDNA4 32 GB（R9700）+ 原生 Linux** 重新立项，先独立复核厂商
  10.5 s/1024² 与 61 s/2048²（双卡），并解决 Qwen 商用许可。
- 若必须用 7900 XTX 24 GB：先立 **17 个图像算子移植 + 外部 conditioning + TE offload** 专项，
  再评估性能与品质；这不是本轮 PoC 的改动量。
- 现有 BF16 产品路径与 QIR EXACT 交付不应被替换。

---

### 证据边界

所有结论来自：锁定的源码、真实 `.rad` 容器头、真实 gfx1100 内核执行、以及此前同机 ComfyUI 基线。
没有引擎级 Radiance 成绩，没有 IQ8R 本地图片，没有 24 GB 实测峰值。任何把这些说成“已跑通”的
表述都不成立。
