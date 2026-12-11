# 一页中文技术摘要 — QIR-RADIANCE-1.1

**任务**：在 WSL2 + RX 7900 XTX 上让 Radiance 2.9.0 真实跑通 Qwen-Image 2.1 IQ8R，并给出性能与品质数据。
**结论**：**跑通了，而且是真 GPU。** 没有伪造 `/dev/kfd`，没有换原生 Linux，没有降分辨率/步数/精度。

## 做了什么

1. **根因**：Radiance 的 AQL 后端把 KFD 当必需，但它的队列/包/信号/代码对象加载本来就是公开 HSA；KFD 只用于事件等待、SDMA 拷贝队列、可用显存、DRM/topology。
2. **方案**：保留 AQL，把 KFD 服务降级为可选（Route A）。三个最小补丁：
   - AQL 后端无 `/dev/kfd` 时走 ROCr/DXG（自举 `HSA_ENABLE_DXG_DETECTION`）；
   - VRAM 可写性改为**实测**（WSL 下 VRAM 是 `---p`），参数环自动落 pinned host；
   - libr3d 设备发现：无 KFD sysfs 时问 HIP；并补上 VAE 单头 attention 768/1152 两行注册。
3. **没做的事**：没有改 kernel 数学、没有改提交语义、没有插入全设备同步、没有用 CPU 参考实现兜底。

## 关键数字（实测）

| 项 | 结果 |
|---|---|
| 1024² / 20 步 | 首图 **18.07 s**；热运行 **18.46 s**（n=10, P95 18.64 s） |
| 2048² / 20 步 | 首图 **102.59 s**；热运行 **105.48 s**（n=2）；40 步 **209.06 s**（n=2） |
| 单图 GPU dispatch | **8,668 次 / 42 种 kernel**（1024²/20 步） |
| IQ8R 计算 | 原生 INT8 W8A8：`v_wmma_i32_16x16x16_iu8`（ISA 1,200 条） |
| 确定性 | 固定种子三次独立进程 PNG **SHA256 相同** |
| 模型常驻 / 峰值显存 | 22.25–22.32 GiB / **24.05–24.14 GiB**（分辨率不改变峰值） |
| Host RSS | 1.79–2.03 GiB，swap 0；8/8 短程稳定 |

## 诚实的状态

- **G05/G06/G07 达成**（首图、全图 GPU dispatch、2048²）。
- **G08 达成**（四格矩阵，见 PERFORMANCE_REPORT）。
- **G09 未做**：本机无 ComfyUI，**不给加速比**。
- **G10 部分**：缩减集 + 目视 + 确定性；144 例全量与 PSNR/SSIM/LPIPS/CLIP/OCR 未完成 → QUALITY_NOT_ESTABLISHED（相对 ComfyUI）。
- **G11 部分**：短程重复；未做 100 张长稳。

## 交付

3 个补丁（`patches/`）、00–11 一键脚本（`scripts/`）、HSA 探针（`tests/`）、W00–W12 报告、原始账本与图像（`evidence/`）、环境/模型/构建清单（`manifests/`）。

## 一句话给决策者

**WSL2 上可以真实跑 Radiance，画质正常、结果可复现；但“比 ComfyUI 快多少”这个问题本轮没有答案，因为没装 ComfyUI——不编数字。**