# 已知限制（LIMITATIONS）

日期：2026-12-11

## 阻断/未完成

1. **ComfyUI A/B 未做（G09 NOT_RUN）**：本机没有 ComfyUI 环境，也没有 QIR-KERNEL-2.0 的冻结工作流与同权重资产，无法建立公平基线。任何加速比都未给出。
2. **品质全量评测未做（G10 部分）**：24 prompt × 3 seed × 2 分辨率的 144 例未跑完；本轮只做了缩减集（见 W10），PSNR/SSIM/LPIPS/CLIP/OCR 缺少配对参考，标记 NOT_ESTABLISHED。
3. **稳定性未达 100 张**：本轮只做了短程重复（见 W11），不足以宣称长稳。
4. **无原生 Linux 对照**：本机只有 WSL2；无法区分“WSL2 差异”与“ROCr 版本差异”。
5. **无 profiler**：rocprof/rocm-smi 在 WSL2 不可用，无法给逐 kernel GPU 时间；性能归因只能到阶段级。

## 技术债

6. **主机等待是轮询**（无 KFD event）：每次同步的唤醒延迟高于原生；未做事件替代。
7. **SDMA lane 不可用**：copy list 退化为 copy kernel（每图 1,419+314 次），占用 CU。
8. **参数在 pinned host**：VRAM 不可被 CPU 写，每次 dispatch 读参数跨链路，launch 开销高于原生。
9. **libr3d selftest 缺 attn_prefix_self / attn_dense 768·1152 的独立 case**：目前只有端到端与轨迹证据。
10. **RSS 缓慢增长**：短程观察到 ~13 MB/次（见 W11），未确认是否为缓存/arena 增长。
11. **其他插件未做跨平台发现**（libr4d/libr2d/libv20/libhalo/libcdna/glm）：本机不需要；若要在 WSL2 跑这些家族，需要同样的补丁。
12. **FP8 容器**：2.9.0 仍拒绝 legacy block-FP8，本轮未涉及。

## 不可用于结论的场景

- 不能把本报告的 WSL2 数据当作原生 Linux 产品性能。
- 不能把 IQ8R 的速度与 ComfyUI FP8 的速度直接相减后归因于 Runtime。
- 不能声称“零 CPU fallback”覆盖所有模型：只覆盖本次 Qwen-Image 2.1 IQ8R 计算图。
