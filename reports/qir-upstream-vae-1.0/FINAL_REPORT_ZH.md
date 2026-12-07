# QIR-UPSTREAM-VAE-1.0 最终报告（中文）

## 结论摘要

在物理 AMD Radeon PRO W7900 Dual Slot 48GB（gfx1100）上，对 ComfyUI
PR #17906 的精确 HEAD `427eebc836cebac17903dd5d35642e1b87de88b5` 完成了独立
验核。上游 B 与保守安全实现 C 均通过数值和性能门禁：

| 分辨率 | A Conv3D | B #17906 | C 安全 guard | B/C 延迟下降 | B/C 加速比 |
|---|---:|---:|---:|---:|---:|
| 1024² | 900.8 ms | 500.8 ms | 500.2 ms | 44.41 % / 44.47 % | 1.799× / 1.801× |
| 2048² | 3388.1 ms | 2128.2 ms | 2126.6 ms | 37.19 % / 37.23 % | 1.592× / 1.593× |

- 完整 VAE 原始浮点输出：A/B/C **位级完全一致**（`torch.equal`）。
- 最终 RGBA 像素：**逐字节一致**，PSNR = ∞，SSIM = 1.0，Alpha 通道独立比较一致。
- Profiler：A 有 680 次 `slow_conv_dilated3d` + 680 次 `vol2col`；B/C 均为 0，
  Conv2D 从 129 次变为 809 次（680 次 CausalConv3d 特化 + 129 次原生 2D resample）。
- 原生 ComfyUI 工作流 `VAELoader → LoadLatent → VAEDecode → SaveImage` 在
  B 和 C、1024² 和 2048² 均成功，输出像素与 harness 完全一致。
- 安全 guard C 相对 B 的性能差异在噪声内：**NO_ESTABLISHED_DIFFERENCE**。

## 关键工程发现

#17906 当前 guard 只检查 `T==1`、ROCm build、`padding_mode=="zeros"` 和
`padding[0]==0`，没有检查 `input.device.type`、dtype、`QuantizedTensor`、
ndim、`args/kwargs`。在 ROCm 版 PyTorch 中，`torch.version.hip` 对 CPU tensor
也非 None，因此 B 会把 CPU 上 `autopad="causal_zero"` 的 T=1 Conv3D 也改成
Conv2D；C08 测试在 B 上真实复现了该行为（fast path counter=1），C 正确回退
（counter=0）。这不是已复现的错误图像，但违反了“CPU 路径不变”的工程契约。
C 同时把本轮已验证范围限制为 BF16；FP16/FP32 HIP 与量化权重未在本轮验证。

## 实验隔离

A/B/C 使用完全相同的 PR HEAD 源码树、依赖、权重、latent、`torch.inference_mode`
计时壳。唯一差异是 `comfy/ops.py._conv_forward` 中的三条分支：
A 删除该分支；B 保持 #17906 原始实现；C 替换为严格 guard。两遍实验分别按
A,B,C 和 C,B,A 顺序执行，每个 cell 10 次同步 event 计时，保留全部单次结果。

## 推荐

- B 与 C 均无严重正确性问题，不阻塞 #17906 合入。
- 建议维护者考虑吸收 C 的 device/dtype/QuantizedTensor/ndim 检查；C 是零成本
  的保守实现参考，不应因此制造重复上游 PR。
- 本报告只验证 W7900 + Qwen-Image 2.1 WanVAE BF16 + 1024²/2048² 单帧路径；
  不宣称其他 GPU、精度、模型或视频路径已通过。

## 证据位置

- `bench/results/qir-upstream-vae-1.0/`：计分板、原始逐次计时、数值表、
  环境、profiler 摘要、pytest 日志、B/C trace。
- `patches/upstream-vae-1.0/`：B→C 最小 guard patch，以及 A→C 完整安全分支 patch。
- `bench/qir_upstream_vae/`：可复现 harness、原生工作流脚本、测试与 FP64 参考脚本。

## 限制

Windows、RX 7900 XTX、RDNA4、NVIDIA、FP16/FP32 VAE、量化 VAE、多帧/真实
temporal cache 视频路径、DiT 生成过程均不在本轮范围。性能数字仅代表 VAE-only
frozen-latent decode。
