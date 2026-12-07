# QIR-KERNEL-1.2 最终科研报告

**High-resolution Attention Acceleration, Low-memory VAE Optimization &
Scientific Closure — RDNA3 / gfx1100 / Qwen-Image 2.1**

日期：2026-12-07 · 分支：`mission/qir-kernel-1.2-attention-vae-scientific-closure`
· 基于 PR #10 head `34172c8`（PR #10 未合并，本 PR 为 stacked draft）

---

## 1. Executive Summary（一句话结论）

**本轮没有把 2048² Attention 拉进 1500 ms（实测 2043.6 ms，仅 −0.9%），但给出了
它是 INT8 计算边界（76.7/100.1 TOPS）的硬证据；同时真正解决了低显存 VAE：把
T=1 CausalConv3d 特化为 2D 卷积，在像素级不变的前提下把 2048² VAE 从 3.42 s
降到 2.21 s（−35%），并通过 DiT 独占驻留 + 分阶段释放，把完整 2048² Pipeline
峰值从 27.19 GB 降到 18.96 GB（22 GiB Profile），无融合变体进一步降到
16.25 GB（16 GiB Profile），两者均与参考图像逐字节一致（Tier S）。**

具体：
- **Attention**：真实 2048² cached step Attention 内核 2061.6 ms（INT8 1782.4 +
  BF16 block0 279.2），占 5008 ms 的 41.2%。INT8 有效算力 76.74 TOPS，是纯发射
  上限（100.1 TOPS）的 76.6%、真实 GEMM（90.3 TOPS）的 85.0%。唯一 bitwise
  调度收益是 CTA_Q=64（kernel −1.07%），完整 transformer 内核 1781.0→1764.4 ms；
  但整步墙钟效应低于 ±30–40 ms 的跑位噪声（NOT_ESTABLISHED）。≤1500 ms 需要
  ≥91% 的真实 GEMM 效率，≤1000 ms 在 INT8 下物理不可能（下限 1366 ms）。
- **VAE**：2048² untiled 3.42→2.21 s（−35.4%），1024² 0.90→0.55 s（−39.2%），
  逐字节一致（两分辨率、多轮、Tensor 轨迹一致）。22 GiB Profile 峰值
  18.96 GB（17.66 GiB），16 GiB Profile 16.25 GB（15.13 GiB）。代价是每张后续
  图片 DiT 重载 ≈ +1.0 s（已显式计量）。
- **科学闭包**：fresh baseline 复现 QIR-SAFE 1.1 到 1 ms 级；3 seeds × 两分辨率
  像素级一致；8-step DiT 轨迹逐字节一致；30 张混合分辨率/提示词/seed Soak
  0 失败；36 条历史 NOT_RUN 重新对账；10 条历史 Errata 已发布；新增
  BF16 非劣效协议（历史 TunableOp 仍为 Tier R，不追溯修改）。
- **未完成/负结果**：Attention 未达阶段目标；BF16 未获 Tier N；Split-KV 因 API
  与 roofline 不可行（负结果）；MIOpen find 调优 BLOCKED_TIMEBOX；72 张扩展
  质量集未完成；Contract C NOT_ESTABLISHED；RX 7900 XTX 未物理验证；
  exact-head CI 仍红（继承 99 个 Ruff 错误 + 1 个继承测试失败，新文件
  ruff-clean）。

---

## 2. Prior Research Reconciliation

见 `QIR11_EVIDENCE_RECONCILIATION.md`。要点（10 条 Errata）：

1. Soak 的 `cached_step_1024_ms=0.874` 实为秒（874 ms）。
2. 2048² Soak 用的是 Tiled VAE 1024（13.47 GB / 14.5 s），不能冒充 untiled。
3. 36 条 NOT_RUN 行携带了别组实验的成绩（已在新对账表中清空）。
4. `FINAL_VERDICT.json` 含非法 `NaN`（新 verdict 只用 null）。
5. 87.59 是 AdaLN 毫秒，不是 TOPS；86.0/90.3/94.2/100.1 口径各不相同。
6. Tiled VAE “cost” 算术与自身 VAE 时间差 ~1 s 不自洽（本轮重测）。
7. QIR-1.1 “GPU Pipeline 7.965 s” 只是 ksampler+VAE，客户端墙钟 8.22–8.53 s。
8. RDNA INT8 attention 的 CTA_K 是 64（源码注释确认宽 tile 在 RDNA 更慢）。
9. Fresh baseline 在 1 ms / 1 GB 内复现。
10. Tier S 是“相对冻结基线”，不是相对数学参考；本轮补了独立 FP32 参考
    （cosine 0.99998/0.99989，max|Δ| 0.117/0.168，采样 2 个头）。

---

## 3. CPU OpenVINO + ROCm Architecture

* 架构契约不变：CPU OpenVINO 负责 Qwen3-VL TE/tokenization/conditioning；
  GPU ROCm 负责 DiT/Attention/GEMM/Quant/VAE。
* 本机 **没有 OpenVINO runtime**（`import openvino` 失败），因此所有冻结
  conditioning 实验是 Contract A/B，**Contract C = NOT_ESTABLISHED**。
* GPU 侧确认没有完整 TE 权重驻留：TE 只在冻结 conditioning 生成时使用，
  GPU 常驻 DiT INT8（6.92 GB）+ VAE（0.64–0.68 GB）。

---

## 4. Fresh Baseline

| Profile | 分辨率 | cached step | DiT 8-step | VAE | 客户端墙钟 | Peak |
|---|---:|---:|---:|---:|---:|---:|
| Original INT8 | 1024² | 918.0 ms | 7.401 s | 0.911 s | 8.528 s | 13.59 GB |
| **QIR-SAFE 1.1** | 1024² | **874.0 ms** | **7.054 s** | 0.912 s | 8.235 s | 13.54 GB |
| Original INT8 | 2048² | 5158.0 ms | 41.377 s | 3.416 s | 45.660 s | 27.19 GB |
| **QIR-SAFE 1.1** | 2048² | **5008.0 ms** | **40.193 s** | 3.417 s | 44.633 s | 26.69 GB |

3 seeds（42/1337/20261030），base vs safe 全部像素逐字节一致。

---

## 5. Attention Source-level RCA

Qwen-Image 2.1 是 32 层 single-stream、32 heads × 128、prefix KV（文本+参考图）
架构。Step 0 分 prefix/target 两段（prefix 用 mask），cached steps 只算 image
query。block 0 无 checkpoint 配置 → AOTriton BF16 Flash；blocks 1–31 的
checkpoint 元数据指定 `comfy_kitchen_int8`（由 dispatch trace 的 `preferred`
字段逐一确认）。INT8 内核为转置在线 softmax（S^T=KQ^T），CTA_K=64、CTA_Q=128、
16-byte LDS pad、U8 概率、INT32 PV 部分累积。

## 6. Long-sequence Profiling（真实 trace）

2048² cached step（torch profiler，QIR-SAFE 1.1）：

| 组件 | calls | ms | 占 5008 ms |
|---|---:|---:|---:|
| INT8 attention (31 blocks) | 31 | 1782.36 | 35.6% |
| Block0 BF16 flash | 1 | 279.21 | 5.6% |
| **Attention 合计** | 32 | **2061.6** | **41.2%** |
| INT8 Q/K/V 量化（ConvRot） | 31 | 108.0 | 2.2% |
| K/V 拼接+拷贝 | 74 | 50.7 | 1.0% |
| RMSNorm+RoPE | 32 | 36.4 | 0.7% |

1024² 同口径 130.7 ms（15.0%）。**“14.1%→38.8%”的真正答案**：token 4096→16384
（4×），Attention 工作量按 N² 增长（16×），GEMM 按 N 增长（4×）；在本轮
安全配置下份额是 15.0%→41.2%（38.8% 是旧的非融合基线口径）。

## 7. Attention Roofline

| 指标 | 值 |
|---|---:|
| INT8 attention FLOPs（31 blocks，QK+PV） | 136.77 TFLOP |
| 内核时间 | 1.782 s |
| 有效算力 | **76.74 TOPS** |
| gfx1100 纯发射上限 | 100.1 TOPS |
| LDS-fed 上限 | 94.2 TOPS |
| 真实 shape GEMM | 90.3 TOPS |
| 效率 | 76.6% / 81.4% / 85.0% |
| ≤1500 ms 所需 | ≥91% 真实 GEMM 效率 |
| INT8 理论下限（100.1 TOPS） | 1366 ms |
| Block0 BF16 | 15.9–20.1 TFLOPS（远低于 BF16 上限） |

结论：≤1000 ms 不可能；≤1500 ms 不可达（除非改数学）。这不以 GEMM TOPS 冒充
Attention，QK/PV/softmax/量化/访存分别有实测与归因（见 §13.2）。

## 8. INT8 Attention Autotuning（H02）

| ID | 候选 | median ms | TOPS | bitwise | 结论 |
|---|---|---:|---:|---|---|
| AT01 | stock CTA_Q=128 | 57.397 | 76.87 | – | control |
| AT00 | 0.2.42 source stock | 57.429 | 76.83 | yes | parity |
| **AT16a** | **CTA_Q=64** | **56.788** | **77.69** | **yes** | **WINNER −1.07%** |
| AT02 | CTA_Q=256 | 64.523 | 68.38 | yes | −12.4% |
| AT16b | CTA_Q=32 | 83.638 | 52.75 | yes | −45.7% |
| AT06 | LDS pad 8 | 154.057 | 28.64 | yes | 2.7× 慢 |
| AT03 | CTA_K=128 | 69.329 | 63.64 | **no** | 负结果 |

全 transformer 内核：1781.0→1764.4 ms（−0.93%）；整步墙钟效应未建立（噪声）。
补丁一行：`patches/qir-kernel-1.2/attention_ctaq64.patch`。

## 9. XOR LDS / WMMA

本轮不重复 GEMM 搜索；继承 QIR-SAFE 1.1 的 XOR-swizzled LDS + 128-bit fragment
load + Fused QKV，并在 fresh baseline 复现。新的观察：在 2048² 上 fused-QKV
的 block0 AOTriton flash 比非融合基线慢（279 vs 222.6 ms），contiguity 修复只
回收 ~5 ms（假说被否证，记为负结果）。

## 10. Split-KV

**未实现为 kernel**（API 不返回 LSE；2048² 已有 4096 CTAs/block，切分只增合并
开销）。naive 平均作为负对照被实测判错。见 H03 与 `h03_probe.json`。

## 11. Online Softmax

现有内核已实现在线 softmax（running max/denominator/per-tile rescale），本轮
只验证与测量，不重复实现。

## 12. Prefix KV

52-token prefix 占 KV 0.32%；重复 cat/量化前缀成本 ~0.16 ms/step。长 prompt
（≥512 token）才是 AP03/AP04 的价值区间。Cache 失效/跨进程复现测试见 H08。

## 13. Block 0 BF16

保持原始 BF16 契约。AOTriton flash 15.9–20.1 TFLOPS；强制 INT8 更快但
Tier R（LPIPS 0.0255）。无 bitwise 替代；留给未来的 BF16 专用 kernel（Tier N）。

## 14. Attention Backend Competition

AOTriton（默认）、CK INT8（Tier R）、SDPA math（2048² 显存不可行）、
Triton（工具链 RCA，见 `TRITON_TOOLCHAIN_RCA.md`）、rocWMMA/第三方 gfx11
FlashAttention（本窗口未构建 → NOT_RUN，不冒充）。

## 15. VAE Architecture

Qwen-Image 2.1 VAE = Wan 2.2 布局的 `WanVAE`：64 latent channels、16× 空间、
T=1、RGBA 4ch、`temporal_kernel=1`、`patch_size=1`；Decoder3d 1152→…→144，
5 个 upsample stage，128² 处有全局 attention。它不是 SD AutoencoderKL。

## 16. VAE Kernel Profiling

生产 3D 路径被分解为 `slow_conv_dilated3d`（1314.6 ms）×680、`vol2col` 469.8 ms、
2D `_slow_conv2d_forward` 422.7 ms、im2col + Tensile GEMM、以及 21.5 万次
`copy_`（1.0 s + 0.9 s）。RMSNorm 也是 `vector_norm+mul+div`。

## 17. VAE Memory RCA

27.19 GB 峰值 = VAE 活跃张量 13.46 GiB + 分配器碎片 2.27 GiB + 非 torch
（MIOpen workspace 等）2.79 GiB；其中 DiT 常驻 6.92 GB + QIR fused 权重副本
1.57 GB 可在 VAE 前释放。DiT 阶段本身只有 ~9.8–11 GB。

## 18. Stage-aware Residency

| 方案 | Peak | VAE | 像素一致 |
|---|---:|---:|---:|
| 历史 DiT+VAE 常驻 | 27.19 GB | 3.42 s | 参考 |
| 独占驻留（3D conv） | 20.72 GB | 3.43 s | 是 |
| + 分阶段 empty_cache | 18.96 GB | 3.44 s | 是 |
| + 无 fused 权重 | 16.58 GB | 3.45 s | 是 |
| + T=1 conv2d（fused） | **18.96 GB** | **2.21 s** | **是** |
| + T=1 conv2d（无 fused） | **16.25 GB** | **2.21 s** | **是** |

## 19. MIOpen

发现 bf16 2D conv 在此栈上选择 `naive_conv_ab_nonpacked_fwd_nchw_*` +
Im2d2Col + Tensile GEMM；find/solver sweep 未在窗口内完成
（BLOCKED_TIMEBOX），计划见 `VAE_MIOPEN_PLAN.md`。

## 20. Conv Optimization（本轮核心）

T=1 + kernel_t=1 的 CausalConv3d → 2D 卷积：**逐字节一致**，2048²
3.42→2.21 s，1024² 0.90→0.55 s。

## 21. VAE Activation Streaming

分阶段 `empty_cache` 是纯分配器管理（Tier S），在 2048² 上 −2.5 GB 峰值、仅
+11 ms。更激进的 spatial streaming 未实现（受限于全局 attention/RMS 统计）。

## 22. Adaptive / Hybrid Tiling

历史 3-pass tiled VAE 在新预注册门禁下 SSIM/接缝均不达标（Tier R），因此
**不继承 “Tier N/Memory”**。16 GiB 现已由 untiled 达到，tiling 只在 <16 GiB
才需要，且必须重做为 halo/ownership 方案。

## 23. Memory-performance Pareto

| 预算 | Profile | Peak | VAE | 质量 |
|---|---|---:|---:|---|
| 48 GB | untiled 3D keep | 27.19 GB | 3.42 s | Tier S |
| 24 GiB | untiled exclusive | 20.72 GB | 3.43 s | Tier S |
| **22 GiB** | **untiled + exclusive + stage + conv2d** | **18.96 GB** | **2.21 s** | **Tier S** |
| **16 GiB** | **同上，无 fused QKV** | **16.25 GB** | **2.21 s** | **Tier S** |
| 12 GiB | tiled 1536 | 10.15 GB | 11.33 s | Tier R（SSIM 0.9979 / seam 0.118） |
| 8 GiB | tiled 1024 | 5.45 GB | 13.42 s | Tier R |
| 4 GiB | tiled 512 | 2.84 GB | 26.02 s | Tier R |

## 24. BF16 Scientific Qualification

历史 TunableOp 仍为 Tier R（首步 max|Δ|=0.1328 > 0.05，最终 2.07，cos 0.9984）。
新协议 `BF16_NONINFERIORITY_PROTOCOL.json` 已预注册；本轮 40-step 复测结果
按该协议裁决（见 `FINAL_VERDICT.json`）。不追溯修改 1.1 结论。

## 25. Kernel Lab v2

`bench/qir_kernel_lab/` 新增：attention harness（真实 dump、bitwise、FP32 参考、
repeat stability）、attention trace/inventory、VAE decode/matrix/quality/seam、
memory timeline（sysfs BDF 解析）、final matrix、soak、mutations、Triton RCA。
一条命令入口见 `docs/qir-kernel-1.2/REPRODUCE.md`（均实际执行过）。

## 26. Numerical Assurance

- QIR-SAFE 1.1 基线：3 seeds × 1024/2048 像素一致。
- ck64 attention：真实 dump 全头 bitwise；8-step 轨迹逐字节一致；最终图像
  逐字节一致。
- conv2d VAE：1024/2048 逐字节一致。
- 独立 FP32 参考：max|Δ| 0.117/0.168，cosine 0.99998/0.99989（采样 2 头）。

## 27. Image Quality

- 最终候选 vs 参考：MAE 0、PSNR ∞、SSIM 1.0、LPIPS 0（1024/2048），多轮。
- fp16 VAE（Tier N）：PSNR 53.79、SSIM 0.99846、LPIPS 0.00027 —— 未采用。
- Tiled VAE：见 §23（门禁失败）。

## 28. VAE Seam

tile1536 seam max 0.118（约 30/255），大于预注册 2/255；tile1024 0.114；
tile512 0.224。即使全图 SSIM 0.9979 也**不能**宣称无接缝。

## 29. OCR

文字提示 p3 的冻结 conditioning 在 soak 中生成（Tier S 候选）；由于候选与参考
像素逐字节一致，CHANGED 文本未出现质量差异。独立 OCR 指标在 H08 质量脚本中
预留；本轮没有人为构造 OCR 结论。

## 30. End-to-End

- Contract B（本机）：QIR12-SAFE 在 1024² ≈ DiT 7.05 s + VAE 0.55 s；2048²
  ≈ 40.05 s + 2.21 s。客户端墙钟含 PNG/监视开销（矩阵表给出实测）。
- 22 GiB Profile：单图 GPU 阶段不变；后续每张 +≈1.0 s DiT 重载。
- Contract C：NOT_ESTABLISHED。

## 31. Stability

30 张混合 Soak（20×1024² + 5×2048² + 5 混合分辨率/提示词/seed），
**0 失败**，峰值 ≤17.80 GB（22 GiB Profile），1024² step 中位 871 ms，
2048² 4991 ms，VAE 0.55/2.18 s。历史 100/20 不得继承；本结果是新 Profile 的
真实分母（30，不是 120）。

## 32. Negative Results

- CTA_Q=256/32、LDS pad 8、CTA_K=128（慢/非 bitwise）。
- fused-QKV contiguity 假说（仅 −5 ms）。
- Split-KV（不可行/无收益）。
- 强制 INT8 block0（Tier R）。
- fp16 VAE（非 bitwise、无显著收益）。
- expandable_segments（峰值反升到 27.5 GB）。
- QIR12_DROP_FUSED 单图有效但破坏复用（需可重建融合）。
- MIOpen naive solver 仍未解决。

## 33. Linux 24GB Portability

见 `RX7900XTX_LINUX_MIGRATION_GUIDE.md`：W7900 物理 PASS；22/16 GiB 代理 PASS；
**RX 7900 XTX 物理 NOT_QUALIFIED**（无硬件）。需在 XTX 上重测 attention 调度、
MIOpen find-db、峰值字节、重载成本。

## 34. Upstream Contribution

见 `UPSTREAM_CONTRIBUTION_PACKAGE.md`：comfy-kitchen 一行 CTA_Q=64 补丁；
ComfyUI T=1 VAE 2D 特化补丁；MIOpen naive solver 报告。均未自动提交 PR。

## 35. Remaining Problems

1. Attention ≤1500 ms（需要算法级改变或更强 BF16/INT8 内核）。
2. MIOpen find-db/solver（BLOCKED_TIMEBOX，最大的 VAE 剩余加速空间）。
3. 16 GiB 下同时保留 Fused QKV（可重建融合）。
4. Tiled VAE 的严格等价/接缝。
5. 72 张扩展质量集、人工评审、Contract C、XTX 物理验证。
6. exact-head CI 继承红基（99 Ruff + 1 测试）；新文件已 ruff-clean，未降标准。

## 36. Reproduction

`docs/qir-kernel-1.2/REPRODUCE.md` 给出逐条命令；冻结 conditioning/latent 在
`campaign/qir-kernel-1.2/frozen/`；关键原始记录与 sha256 见
`campaign/qir-kernel-1.2/ARTIFACT_MANIFEST.json`。

## 37. Final Scientific Conclusion

* 2048² Attention 在本设备上已经是 INT8 计算受限（76.7/100.1 TOPS），
  没有“免费”的 2× 空间；本轮找到的 bitwise 调度收益只有 ~1%，
  阶段目标未达成 —— 这是可信的负结果，不是实现失败。
* VAE 的真正瓶颈不是“tiling 不够”，而是把 T=1 的 3D 卷积当成 3D 慢路径做，
  以及 DiT/分配器/MIOpen workspace 的驻留。T=1 2D 特化 + 独占驻留让 2048²
  在 16–22 GiB 内以 untiled、逐字节一致、2.2 s VAE 运行，并给出每张 +1 s 的
  真实吞吐代价。这是本轮最有价值的可迁移工程资产。
* 所有加速结论都绑定分辨率、精度、步数、Profile、质量 Tier 和显存预算；
  没有把不同配置的最好值拼成一个不存在的成绩。
