# K02 — ComfyUI 环境与运行日志（过程记录）

日期：2026-12-11

## 环境决策与路由

1. ComfyUI 0.43.0（commit b5a4321，X01 任务本地源码复制；GitHub 网络不可用 <50KB/s，codeload/镜像全失效）。
2. torch 2.14.1+rocm7.2（与 WSL ROCm 7.2.4 用户态同代；pip 单连接 ~380KB/s → aria2c 16 连接 15MiB/s 拉取后本地安装）。
3. 依赖坑（记录给孟总团队）：
   - `python3-venv` 缺失（ensurepip 不可用）→ apt 安装；
   - pip 拒绝非规范 wheel 文件名 → 必须重命名 `torch-2.14.1+rocm7.2-cp312...whl`；
   - torch 依赖 `triton-rocm~=3.8.0` 仅在 download-r2.pytorch.org（pypi 缺、清华镜像缺）；
   - 新包（comfy-aimdo、workflow-templates-media-assets）不在镜像 → pypi.org 直连可用；
   - **torch 在 WSL2 初始化即 abort**：rocprofiler-register 见 0 agents → fatal；`ROCPROFILER_REGISTER_ENABLED=0` + `HSA_ENABLE_DXG_DETECTION=1` 解决。
4. 模型：全部复用 Windows 本地（X01 已验证 SHA256），int8/bf16 双套 24+31GB rsync 至 ext4；`models/` 用符号链接接入（tarball 自带空目录需先 rmdir）。
5. ComfyUI 图缓存陷阱：同 seed 同 prompt 的重复提交=缓存命中秒回（X01 协议 v1.3 的 seed 纪律即为此）→ warm/hot 使用偏移 seed。

## 公平性设置（正式对照口径）

- C0（标准）：`qwen_image_2.1_bf16` DiT + `qwen3vl_8b_bf16` TE；C1（优化/int8）：两者 int8_convrot。VAE 共用 bf16。
- workflow：UNETLoader/CLIPLoader(qwen_image)/VAELoader/CLIPTextEncode/EmptyLatentImage/KSampler(euler, simple, cfg=1.0, denoise=1.0)/VAEDecode/SaveImage — 与官方 Qwen-Image-2.1 模板一致。
- Radiance 侧为引擎默认（FlowMatchEulerDiscreteScheduler 语义 = euler/simple/cfg1 组合）+ 同 prompt + seed 42（cold）。
- 监控：websocket per-node 计时 + /system_stats VRAM 采样（X01 RunMonitor）。
- 已知不可消除差异：初始 latent RNG 实现不同（跨引擎像素级对比不可能）；量化路径 IQ8R(group256/fwht128) vs int8_convrot（同为 8-bit 旋转量化家族）— PRACTICAL_PIPELINE_COMPARISON 口径披露。
