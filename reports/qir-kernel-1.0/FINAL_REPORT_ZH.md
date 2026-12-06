# QIR-KERNEL-1.0 最终科研报告

**RDNA3 DiT Kernel Acceleration & Numerically Safe Operator Fusion**
**日期：** 2026-12-06 · **主硬件：** 物理 AMD gfx1100 48 GB（W7900 级）
**基线分支：** PR #8 head `538aca6e…`（未合并，堆叠研究分支）
**迁移目标：** Linux RX 7900 XTX 24 GB（本轮未进行目标硬件物理验证）

---

## 1. Executive Summary

本轮首先复现了冻结契约：Turbo INT8 ConvRot 8-step、1024²、Euler/Simple、CFG 1.0
在当前 W7900 上为 **9.02 s（1 s 轮询协议）/ 8.535 s（0.1 s 精确轮询）**，DiT 7.40 s，
与历史 BEST 完全一致；BF16 40-step 为 63.85 s（历史 55.21 s，差异来自当前
torch 2.10/hipBLASLt 的 4096³ BF16 GEMM 只有 52 TFLOPS，已记录为环境漂移）。

最新真实 profiling 推翻了两条常见假设：

1. DiT **不是**“dequantize-on-use 的 BF16 GEMM”。INT8 ConvRot 走真正的
   INT8 WMMA GEMM（192 个/step，约 85 TOPS），没有 BF16 权重量化物化；
2. Qwen-Image **2.1** 是**单流**模型，不存在任务书里的 `add_q/k/v` 双流投影；
   文本/参考行由精确 prefix KV cache 处理。真正可做的是单流
   `to_q/to_k/to_v` 三 GEMM → 一 GEMM。

据此实现的 **Fused QKV** 是严格 Tier S：固定条件化后在 INT8 与 BF16 上
8/8 步逐位一致、最终像素完全一致。真实端到端 DiT 从 7.400 s 降到 7.292 s
（**+1.46%**，配对 95% CI [−0.112,−0.055] s）；但 pre-registered 性能门禁是
≥2.0%，且客户端 E2E 的 CI 跨 0，因此 **未获生产准入**（QIR-S1 研究候选）。

强制 CK attention 使 DiT 到 7.212 s（+2.57%），但固定条件下轨迹显著偏离
（末步 latent max|Δ|=1.09，cosine 0.9967），判为 **Tier R**，拒绝。
2048² 在 48 GB 上可跑（45.7 s，44.2 GB device peak），但 Fused QKV 在 2048²
没有 DiT 收益（−0.44%，混合结果），列入负结果。24 GB XTX 需要分阶段 TE
或 INT8 TE，并仍需大幅削减 2048² attention scratch；本轮只有迁移方案，
**没有目标硬件成绩**。人工质量评审仍为 PENDING_HUMAN_REVIEW。

---

## 2. 研究问题与技术背景

任务书要求回答：Qwen-Image 2.1 在 RDNA3 上的真实瓶颈、YuE2 B4-Safe 方法能否
推广、能否在不改变权重/精度/步数/Sampler/Scheduler/质量契约的前提下加速、
收益来自哪里、哪些能迁移到 7900 XTX、哪些值得上游贡献。

本轮的可证伪结论是：**当前 INT8 路径已高度融合且 GPU 98.9% busy；GEMM 占
72.9% 且已到实测库上限（~85 TOPS），因此“再融合几个 elementwise”不会带来
任务书期望的 20%+ 收益。唯一严格安全的可移除工作是 QKV 输入旋转/量化与
GEMM launch 的重复，实测仅 1.46% DiT。** 这是负结果占主导的科研结论，而不是
营销数字。

## 3. YuE2 B4-Safe 迁移分析

YuE2 的成功来自 Batch-1 GEMV：Rows1、Fused QKV、Fused Gate/Up、Wave32、
LDS 复用、FP32 累加、能力分级 dispatch、固定轨迹数值门禁和 fail-closed。
Qwen-Image DiT 的主负载是 **GEMM**，不能把 GEMV 倍数外推。可迁移的是方法论：
- 先 profiling 再实现；- 融合相同输入/相同语义的 projection；
- 固定输入轨迹做逐位/ULP 门禁；- 负结果与失败 RCA 必须保留；
- capability/shape/dtype gate 与回退。
不可直接迁移的是 Rows1/GEMV kernel 本身：DiT 的 M=4096/16384，GEMV 调度不适用。
本轮把“Fused QKV”思想落地为 INT8 QuantizedTensor 的按输出行拼接，既保持
ConvRot 语义又获得逐位一致。

## 4. 实验环境

| 项 | 值 |
|---|---|
| GPU | 物理 gfx1100 48 GB，96 CU，Wave32，UUID `GPU-20ce0bf9cd50a8c2`，PCIe 4.0 x16 |
| 驱动/用户态 | ROCm driver 7.1.3；HIP 7.2.53211；hipBLASLt 1.2.70204；rocBLAS 5.2.70204 |
| PyTorch | 2.10.0+rocm7.2.4（预装，未升级/降级） |
| ComfyUI | 0.43.0，commit `b5a4321…`，tree `283f983d…`（与 GitHub API 校验） |
| comfy-kitchen | 0.2.40（HIP backend 已注册） |
| 存储 | /workspace NFS 25 GB（起始剩 2.8 GB）；overlay 190 GB 放权重/临时数据 |
| 模型 | Comfy-Org/Qwen-Image-2.1 @ `aacf31a6…`，逐文件 SHA256 校验 |

历史 Linux 实验是 ROCm 7.2.1/torch 2.9.1；本轮是 7.2.4/2.10.0。未修改系统，
所有新依赖在隔离 venv。历史与本轮数字严格分开。

## 5. 原始性能基线（本轮真实复现）

| Profile | 精度 | 步数 | 分辨率 | warm total | DiT | step | VAE | device peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| REF-BF16-40 | BF16 | 40 | 1024² | 63.854 s | 62.413 | 1.558 | 0.911 | 33.9 GB |
| QIR-S1-FUSED-QKV-BF16-40 | BF16 | 40 | 1024² | 62.896 s | 61.547 | 1.537 | 0.913 | 37.3 GB |
| REF-TURBO-BF16-8 | BF16 | 8 | 1024² | 13.840 s | 12.507 | 1.555 | 0.912 | 33.2 GB |
| REF-TURBO-INT8-8 | INT8 | 8 | 1024² | 8.535 s | 7.400 | 0.917 | 0.911 | 27.2 GB |
| REF-TURBO-INT8-CK-8 | INT8 | 8 | 1024² | 8.520 s | 7.322 | 0.908 | 0.910 | 27.2 GB |
| REF-TURBO-INT8-2048 | INT8 | 8 | 2048² | 45.763 s | 41.324 | 5.156 | 3.417 | 44.2 GB |

历史 BEST 9.02 s 在当前环境复现为 9.02 s（1 s 轮询）/8.535 s（0.1 s 轮询）。
轮询从 1 s 改为 0.1 s 只是消除客户端量化，不改变 GPU 工作；两套口径均保留。
BF16 40-step 比历史慢 15.7%，根因是当前栈 4096³ BF16 GEMM 52 TFLOPS
（历史约 60），attention 439 ms 与历史 ~430 ms 接近；不是 QIR 优化造成的。

## 6. 最新 GPU Profiling

单次 cached DiT step（M=4096，32 blocks，torch profiler；profiler 自身 +100%
开销，只用于归因）：

| 类别 | INT8 ms/step | 占比 | BF16 ms/step | 占比 |
|---|---:|---:|---:|---:|
| GEMM | 673.58 | 72.9% | 1046.55 | 66.9% |
| Attention（INT8 CK 31 + flash 1 / BF16 flash 32） | 130.63 | 14.1% | 439.44 | 28.1% |
| 激活旋转+量化 | 62.75 | 6.8% | 0 | — |
| elementwise/cat | 20.18 | 2.2% | 42.35 | 2.7% |
| AdaLN | 18.06 | 2.0% | 18.44 | 1.2% |
| RMSNorm+RoPE | 9.39 | 1.0% | 9.56 | 0.6% |
| GPU busy | 915.8 / 925.7 ms = **98.9%** | | 1556.4 / 1563.5 = **99.5%** | |

GPU 几乎无空闲，torch.compile/HIP Graph 不可能靠消除 host 开销获得 2% 以上收益，
因此有证据地拒绝（不是跳过）。

## 7. GEMM Shape 分析

| 算子 | M | N | K | 调用/step | ms/step | TOPS/TFLOPS |
|---|---:|---:|---:|---:|---:|---:|
| QKV ×3 | 4096 | 4096 | 4096 | 3 | 174.9 | 85.8 TOPS |
| QKV fused | 4096 | 12288 | 4096 | 1 | 158.4 | 85.5 TOPS |
| attn out | 4096 | 4096 | 4096 | 1 | 58.1 | 85.8 TOPS |
| MLP gate_up | 4096 | 24576 | 4096 | 1 | 310.8 | 86.0 TOPS |
| MLP down | 4096 | 4096 | 12288 | 1 | 129.8 | 84.9 TOPS |
| BF16 QKV+out | 4096 | 4096 | 4096 | 4 | 336.0 | 52.3 TFLOPS |
| BF16 gate_up | 4096 | 24576 | 4096 | 1 | 436.6 | 60.3 TFLOPS |
| BF16 down | 4096 | 12288 | 4096 | 1 | 273.1 | 60.3 TFLOPS |

1024² 时 prefix 文本仅 52 token，prefix cache 使 step≥2 只计算 4096 图像行；
2048² 时 M=16384，attention O(S²) 成为主要显存/时间来源。

## 8. Roofline 分析

- 实测 copy 带宽 **701.8 GB/s**（标称 864 GB/s 的 81%）。
- BF16 GEMM 52.3（方阵）–60.3 TFLOPS（大 N）；INT8 GEMM ~85 TOPS
  （comfy-kitchen 与 `torch._int_mm` 一致，换库无收益）。
- INT8 attention 图像段 74 TFLOPS；BF16 flash 20.2 TFLOPS。
- cached INT8 step 925.7 ms，GEMM 72.9%：GEMM 减半 → 1.57× step 上限；
  去掉全部 attention → 1.16×；去掉全部旋转量化 → 1.07%。
- E2E：DiT 7.40/8.54 s=86.7%，VAE 0.91 s=10.7%，固定开销 0.23 s；即使 DiT
  无限快，客户端 E2E 上限也只有 ~7.5×。

## 9. Dual-Stream Fused QKV（真实 2.1 重定义为单流）

源码审计发现 2.1 的 `comfy/ldm/qwen_image21/model.py` 只有一个 Attention，
`to_q/to_k/to_v` 作用在拼接后的 text+image 单序列上；无 `add_*`。因此执行矩阵
改为 S0 baseline、S1 fused single-stream QKV、S1-BF16、S2 fused+CK（Tier R）。

实现：INT8 拼接三个 `TensorWiseINT8Layout` 的 int8 qdata 与 per-row FP32
scale，保留 ConvRot/group=256，交给同一个 `comfy_kitchen.int8_linear`；
BF16 直接拼接权重走一个 F.linear；默认 replace 模式释放原三份权重，避免
常驻显存翻倍。全部通过 opt-in custom node，未改 ComfyUI 源码。

性能归因：QKV GEMM 174.9→158.4 ms（9.4%），激活旋转/量化 62.8→52.5 ms，
GEMM launch 192→128；step 925.7→910.2 ms。端到端 DiT +1.46%，total +1.04%。
BF16 8-step DiT +1.18%，total +0.10%（VAE/开销稀释）。

## 10. hipBLASLt 调优

交付了 hipBLASLt ext 与 rocBLAS solution sweep 工具，但小矩阵 layout 校验失败
（8×5×7 控制误差 3.38；两个库彼此一致，错在工具的 row-major↔column-major
描述符推导）。因此所有 sweep TFLOPS 判为 INCONCLUSIVE，未用于任何结论。
这是一个保留的负结果/RCA，而不是“调优成功”。BF16 方阵 52 TFLOPS 与 60 TFLOPS
的差距是下一步值得用修正后的工具重新研究的方向。

## 11. RDNA3 WMMA 和 HIP Kernel

INT8 热 kernel 本身就是 gfx1100 WMMA（comfy-kitchen
`gemm_wmma_kernel<MmaInt8,…128,128,128…>`）。`torch._int_mm` 的 85.8 TOPS 与
comfy-kitchen 相同，说明换 GEMM 库没有余量；comfy-kitchen 还额外融合了
旋转/量化/scale epilogue。自定义 Triton GEMM 工具已交付（正确性校验），
结果见 K03 报告；完整 rocWMMA HIP kernel 本轮 NOT_RUN。

## 12. INT8 Dequant-GEMM Fusion

源码级 RCA 证伪了“每次 Linear 重复反量化 BF16 权重”的假设：checkpoint 的
192 个线性层全部是 `int8_tensorwise + convrot(256)`，权重以 int8 常驻，
`int8_linear` 直接做 INT8 WMMA + int32 累加 + rowwise scale/BF16 epilogue。
没有完整 BF16 中间权重量化/物化，也就没有可消除的 dequant 流量。真正重复的是
QKV 同一个输入的 3 次旋转+量化，已由 Fused QKV 消除（逐位一致）。

## 13. Attention 和 DiT Block Fusion

- checkpoint 自带 `comfy_attention.config`（blocks 1–31 选 CK int8），block 0
  无配置走 AOTriton flash。这解释了历史 LF2=LF3：`--use-ck-attention` 只改
  block 0，实测仅 +1.02% DiT，且固定条件下轨迹超过 Tier-N 阈值，判 Tier R。
- 2.1 已融合：SwiGLU gate/up 单 GEMM、SiLU 折入 down 输入量化器、融合
  RMSNorm+RoPE、AdaLN、gated residual、精确 prefix KV cache、单份 modulation。
- 前缀 KV `torch.cat` 约 9 ms/step（1%）；QK norm/RoPE 融合进 QKV epilogue
  约 0.7%；均低于 2% 门禁且需要深层 kernel 改动，记录为 NOT_RUN/负结果。
- torch.compile/HIP Graph 因 98.9% GPU busy 被有证据地拒绝。

## 14. 数值误差分析（固定条件化）

| 对比 | 输入逐位 | 输出逐位 | 最终像素 | Tier |
|---|---|---|---|---|
| INT8 fused QKV vs baseline | 8/8 | 8/8 | 完全一致（MAE 0，PSNR ∞，SSIM 1） | **S** |
| BF16 fused QKV vs baseline | 8/8 | 8/8 | 完全一致 | **S** |
| 强制 CK vs baseline | step0 是，之后否 | 0/8 | SSIM 0.976，LPIPS 0.0246 | **R** |

CK 末步 latent max|Δ|=1.0898、cosine 0.99667，超过预注册 Tier-N 门限
（max|Δ|≤0.05，cosine≥0.9999），因此拒绝，尽管它快 1.02%。

## 15. 逐采样步轨迹

固定条件化后，Fused QKV 在 8 个采样步的 latent 输入、context、noise
prediction 全部 SHA256 相同；CK 的偏差从 step0 的 0.195 逐步放大到 step7 的
2.41。逐行数据在 `DENOISING_TRAJECTORY_MATRIX.csv`。

## 16. 图像质量（正常 pipeline）

**关键发现：基线自身跨进程不可复现。** 同一 prompt/seed、两个独立 server 的
baseline-vs-baseline 图像 LPIPS 中位 0.0116、最大 0.0510，SSIM 最低 0.9457。
原因是 Qwen3-VL TE 的 AOTriton flash reduction 跨进程不确定（context max|Δ|=0.25，
cosine 0.99998）；DiT/VAE 在固定条件下是逐位确定的。因此单对
baseline-vs-candidate 的图像差异被 TE 噪声污染，历史“INT8 near-lossless
LPIPS 0.005–0.031”也落在该噪声带内，不能单独证明 INT8 无损。

| 对比 | LPIPS median | LPIPS max | SSIM median | SSIM min | PSNR median |
|---|---:|---:|---:|---:|---:|
| baseline vs baseline | 0.0116 | 0.0510 | 0.9835 | 0.9457 | 30.04 |
| fused QKV | 0.0102 | 0.0534 | 0.9880 | 0.9385 | 30.83 |
| forced CK | 0.0146 | 0.0824 | 0.9854 | 0.9072 | 31.23 |
| fused+CK | 0.0134 | 0.1472 | 0.9795 | 0.8475 | 30.28 |

Fused QKV 与噪声地板不可区分（中位甚至略好）；CK 有更长的坏尾。

## 17. 中文和英文排版

冻结 p3 期望上屏文字：`星际远航2026年10月30日全球上映`。RapidOCR PP-OCR 在
全部 24 张 p3 图像（baseline 重复、fused、CK、fused+CK）上逐字读出该串，
归一化后 CER=0.000、exact 24/24。这支持排版保持，但不替代人工三档评审。

## 18. 端到端性能

| 配置 | DiT median | Δ DiT | total median | Δ total | 准入 |
|---|---:|---:|---:|---:|---|
| REF-TURBO-INT8-8 | 7.400 | — | 8.535 | — | reference |
| QIR-S1-FUSED-QKV | 7.292 | +1.46% | 8.446 | +1.04% | **FAIL** <2% DiT；E2E CI 含 0 |
| QIR-S1-FUSED-QKV-BF16 | 12.358 | +1.18% | 13.829 | +0.10% | FAIL <2% |
| QIR-S1-FUSED-QKV-BF16-40 | 61.547 | +1.39% | 62.896 | +1.50% | FAIL <2% gate (Tier S) |
| QIR-S1-CK-FUSED | 7.212 | +2.57% | 8.308 | +2.66% | REJECT Tier R |
| REF-TURBO-INT8-2048 | 41.324 | — | 45.763 | — | reference |
| QIR-S1-FUSED-QKV-2048 | 41.507 | −0.44% | 45.704 | +0.13% | NEGATIVE (无 DiT 收益) |

配对 bootstrap（5000 次，n=9）：Fused INT8 DiT CI [−0.112,−0.055] s 显著；
total CI [−0.285,+0.048] 含 0。BF16 fused DiT CI [−0.195,−0.141] s；
2048 fused 无显著收益且方向不一致。

## 19. Ablation

- QKV fusion 自身：QKV GEMM 174.9→158.4 ms，quant 62.8→52.5 ms；step −1.7%。
- CK 自身：block 0 flash→int8，step −1.0%，但 Tier R。
- 两者叠加：step −2.4%，total −2.66%，数值 Tier R。
- 不存在可相加的独立 GEMM 加速：INT8 库已到实测上限。
- BF16 fused 在 8-step DiT +1.18%，40-step DiT +1.39%（61.547 vs 62.413 s，配对 CI [−0.924,−0.802] s），total +1.50%；仍低于 2% 门禁。
- 2048² 上 QKV fusion 不再有效（DiT −0.44%），因为 attention/内存占比上升。

## 20. VRAM 分析

- 1024² INT8 baseline torch peak 26.25 GB，device peak 27.2–30.7 GB；
  fused 25.55/27.6 GB，常驻不增加（replace 模式）。
- 2048² baseline device peak **44.19 GB**，torch 仅 29.65 GB；非 torch 的
  attention/GEMM scratch 是隐藏大头。
- 权重常驻：INT8 DiT 6.92 + BF16 TE 16.72 + VAE 0.64 = **24.28 GB**，
  单这一项已超过 24 GB 物理容量。
- 24 GB 必需：分阶段 TE（encode 后释放）或 INT8 TE（9.35 GB）。实测 INT8 TE +
  fused QKV 在 1024² 的 device peak 为 **18.5–20.8 GB**，是唯一有实测依据、
  可能装进 24 GB 的全常驻方案；但 INT8 TE 对 p1 中文场景 LPIPS 0.0354、
  SSIM 0.960（p3 OCR 仍 CER 0），人工排版评审必须独立完成。
- INT8 TE + fused 在 2048² 的 device peak 为 35.7–35.9 GB（vs BF16 TE 44.2 GB），
  仍高于 24 GB，需再削减约 12–14 GB scratch。
- BF16 TE + `--lowvram` 在 1024² 的 device peak 仅 9.4–10.1 GB、warm cached
  prompt 8.41 s，但 fresh prompt 因 TE reload 需 14–25 s。这是 24 GB 最稳的
  容量路径，代价是换 prompt 的延迟。
- 以上均为 48 GB 上的代理/逻辑预算实验，不等价于真实 24 GB 卡。
- 逻辑 allocator cap 或 `--lowvram` 不等价于真实 24 GB 卡，必须物理验证。

## 21. Extended Stability

实际执行的是 **30×1024² + 5×2048²**（目标 100/20 未达到，真实分母如实披露）：
1024² 30/30 PASS，median 8.748 s，min 8.718（首请求 24.894 含加载），
last-five 8.745–8.915，计时漂移 −0.104 s/run（收敛，不是退化）；2048² 5/5 PASS（median 46.224 s，min 46.169，首请求 60.42 含加载）。
外部 2 s VRAM 采样：稳态 25.15 GiB、瞬态峰值 29.69 GiB，首尾稳态均为 25.15 GiB，
无单调泄漏；soak 自身 `vram_peak_mb=0` 是 Windows 设备名 grep 的监视器限制，
不是 0 VRAM。无 NaN/崩溃/非法 PNG；OOM recovery 未真实触发（NOT_RUN）。
独立进程复验：INT8 baseline 两次（9.02 s 协议与 8.535 s 精确协议）、fused 两次，
均无异常；2048 full 9 次稳定 45.6–45.8 s。

## 22. 失败实验与源码级 RCA

1. VAE 并行下载拼接损坏（Range 语义）→ v2 严格校验；已修复。
2. 误连 orphan ComfyUI（venv symlink 导致 yaml 缺失，旧监听器应答健康检查）
   → 现在端口占用即拒绝 + 校验自身 boot log；已修复。
3. hipBLASLt/rocBLAS sweep layout 校验失败 → 数据作废，工具保留，OPEN。
4. BF16 40-step 比历史慢 15.7% → 环境漂移（方阵 GEMM 52 vs 60 TFLOPS），
   非本轮优化；已记录。
5. 基线跨进程不可复现（TE 非确定）→ 用固定条件化做数值门禁；生产质量
   需要确定性 TE 或条件缓存；建议上游修复/提供确定性开关。
6. CK 加速但 Tier R → 拒绝，不放进 Safe。
7. 2048² QKV fusion 无收益 → 负结果，如实报告。
8. 前缀 KV cat、QK norm+RoPE 融合、torch.compile → 上限 <2% 或无收益，
   有证据地 NOT_RUN。

## 23. Linux RX 7900 XTX 迁移指南

完整指南见 `docs/qir-kernel-1.0/RX7900XTX_LINUX_MIGRATION_GUIDE.md`，可移植性
矩阵见 `RX7900XTX_LINUX_PORTABILITY_MATRIX.csv`。结论：
- Fused QKV Python 源码可直接复用；INT8 bitwise 性质需在目标 hipBLASLt/
  comfy-kitchen 构建上重新验证。
- 1024² Fast 建议分阶段 BF16 TE 或 INT8 TE；后者必须过独立排版/人工门禁。
- 2048² 在 24 GB 上未成立（W7900 44.2 GB peak），需要 attention/VAE scratch
  的实质削减；标 NOT_ESTABLISHED。
- BF16 40-step Quality 在 24 GB 上权重已超容量，标 BLOCKED（除非分阶段/
  offload，性能会显著下降）。
- 所有未在目标卡执行的命令标 REQUIRES_PHYSICAL_VALIDATION；本轮**没有**
  7900 XTX 物理成绩。

## 24. ROCm 上游贡献价值

- comfy-kitchen：QKV 共享输入旋转/量化的融合模式与逐位测试；prefix KV
  split-attention 的 workspace 优化建议。
- hipBLASLt/rocBLAS：方阵 BF16 heuristic 在 4096³ 只有 52 TFLOPS 而大 N
  60 TFLOPS，值得上游用修正后的 sweep 复核；GPU/ROCm/shape keyed algorithm
  cache 是合理贡献。
- ComfyUI：TE 跨进程非确定性的最小复现（同 prompt/seed 两次 server）与
  确定性开关建议；这是质量 A/B 的基础设施问题。
- 详细 package 见 `reports/qir-kernel-1.0/UPSTREAM_CONTRIBUTION_PACKAGE.md`。
本轮只向个人仓库推送，不向第三方自动提 PR。

## 25. 复现指南

```bash
# env: ComfyUI b5a4321, comfy-kitchen 0.2.40, torch 2.10+rocm7.2.4
python -m bench.linux_w7900 run --experiment REF-TURBO-INT8-8 --date base
python -m bench.linux_w7900 run --experiment QIR-S1-FUSED-QKV --date fused
python -m bench.qir_kernel.trace_run --cond-path cond/p1_s42.pt ...  # fixed-cond Tier S
python -m bench.qir_kernel.microbench --out results/microbench --bandwidth
python -m bench.qir_kernel.soak --runs 100 --out results/soak
pytest tests/qir_kernel -q
```
每个记录含 env_ref、attention evidence、image SHA256、step times、VRAM；
所有最终数字可用 `bench/qir_kernel/scoreboard.py` 从原始 JSON 重算。

## 26. 已知局限

- 只有 W7900 48 GB 物理数据；7900 XTX 24 GB 未验证。
- 人工质量评审 PENDING；没有声称绝对质量通过。
- 基线 TE 跨进程非确定，端到端 bitwise 不可得；已用固定条件化隔离优化。
- n=9 配对样本，尾延迟/长稳需更多样本；soak 若未达 100/20 会披露。
- hipBLASLt sweep 工具 layout bug 未修复，BF16 调优结论为空。
- 2048² 只有 INT8；BF16 2048² 未跑（容量门禁）。
- 历史 BF16 数字与本轮不同栈，不能混用。

## 27. 下一阶段研发建议

1. 修正 hipBLASLt/rocBLAS sweep 的 layout，系统搜索 4096³ BF16 算法；
   若找到 60+ TFLOPS 的稳定算法，做 shape-keyed cache 与数值门禁。
2. 实现 QKV GEMM epilogue 融合 RMSNorm+RoPE（目标再省 ~0.7–1%），
   以及 split-KV attention 去掉 prefix cat（~1%）。
3. 在真实 7900 XTX 上完成 24 GB 分阶段 TE / INT8 TE / 2048² OOM 矩阵。
4. 修复 TE 确定性（math SDPA 或确定性 kernel），恢复端到端 bitwise A/B。
5. 探索 INT8 WMMA 更大 tile/更高 occupancy 的自定义 kernel；当前 85 TOPS
   相对厂商标称仍有距离，但需要真 kernel 工作而非算子融合。
6. 人工评审 frozen grids，给出三档结论。

## 28. 最终科研结论

**SCIENTIFIC_RESEARCH_COMPLETE，但 OPTIMIZATION_ADMITTED=false。**
本轮用真实硬件和可复算证据回答了瓶颈问题：INT8 DiT 是 73% GEMM、98.9%
GPU busy、GEMM 已到实测库上限；真正可安全消除的是 QKV 的重复输入变换，
实测 +1.46% DiT / +1.04% E2E，严格 Tier S，但低于预注册 2% 门禁且 E2E CI
含 0。强制 CK 的 +2.57% 因数值退化（Tier R）被拒绝；2048² 无收益。
24 GB XTX 迁移需要分阶段/低精度 TE 与大幅 scratch 优化，本轮只交付方案，
未交付目标硬件成绩。质量绝对验收仍 PENDING_HUMAN_REVIEW。
