# QIR-KERNEL-1.2 晨报

**一句话：本轮没有真正把 2048² Attention 提升到目标（仅 −0.9%，且是计算边界），但解决了低显存 VAE 的速度问题（untiled 像素级不变，−35%）并取得两项新的 QIR-SAFE 准入：22 GiB 和 16 GiB 的 untiled 内存 Profile。**

## A. H00–H09 完成矩阵

| WP | 状态 | 已执行 | 核心成果 | 未完成 | 证据 |
|---|---|---|---|---|---|
| H00 | PASS | 环境锁定、Errata、fresh baseline 3 seeds | QIR-SAFE 1.1 复现到 1 ms；像素一致 | – | reports/H00, campaign/H00* |
| H01 | PASS | 768–2048 全 step trace + 两种 profiler | Attention 14.95%→41.2%；76.7 TOPS roofline | – | bench/results ATTENTION_* |
| H02 | PASS_WITH_LIMITS | 7 个调度变体 + 真实 dump | CTA_Q=64 bitwise −1.07% 内核 | 阶段目标未达；整步效应未建立 | ATTENTION_TILE_SCOREBOARD, patches/ |
| H03 | PASS_WITH_LIMITS | 查询分块、split-KV 负对照、prefix 分析 | 分块更慢；split-KV 不可行（无 LSE） | KV 量化融合未做 | h03_probe.json, H03 报告 |
| H04 | PASS_WITH_LIMITS | 强制 INT8 block0、Triton RCA | 快 3.4% 但 Tier R（SSIM 0.399）；hip libdevice 无 rint | 无 BF16 替代内核 | forcedck, triton_rca |
| H05 | PASS | VAE 架构、算子热点、峰值时间线 | 3D im2col 分解 + 分配器/MIOpen workspace RCA | – | VAE_* csv, H05 报告 |
| H06 | PASS_WITH_LIMITS | 驻留、stage release、T=1 conv2d、Pareto | VAE 2.21 s（−35%），22G/16G Tier S | MIOpen find 调优 | VAE_* csv, H06 报告 |
| H07 | PARTIAL | BF16 40-step fresh pair；36 NOT_RUN 对账；新协议 | 65.3→55.3 s，仍 Tier R（不追溯） | TunableOp 算法级搜索 | BF16_*，H07 报告 |
| H08 | PASS_WITH_LIMITS | 8-step 轨迹、6+5 mutations、跨进程/提示词复现 | 8/8 bitwise；mutations 全检出 | 72 张集、人工评审 | trajectory_compare, mutations |
| H09 | PASS_WITH_LIMITS | 7+3 分辨率矩阵、30 张 Soak | 0 失败，22G 峰值 17.8 GB | Contract C、XTX | FINAL_* csv, soak.json |

## B. 主要 Attention 结果

| Metric | Baseline | Optimized | Improvement |
|---|---:|---:|---:|
| 1024² Attention / Step | 130.7 ms | ~129.6 ms | ~−0.8% |
| 2048² Attention / Step | 2061.6 ms | 2043.6 ms | −0.87% |
| Block 0 | 279.2 ms | 279.2 ms | 0 |
| Blocks 1–31 | 1782.4 ms | 1764.4 ms | −1.01% |
| 2048² Cached Step | 5008 ms | 4991 ms | −0.34% |
| 2048² Full DiT | 40.193 s | 40.063 s | −0.32% |

阶段目标 ≤1500 ms 未达；≤1000 ms 在 INT8 下物理不可能（下限 1366 ms）。

## C. 主要 VAE 结果

| Profile | VRAM | VAE Time | GPU Pipeline | Quality |
|---|---:|---:|---:|---|
| Historical Untiled | 27.19 GB | 3.417 s | 43.61 s（compute） | 参考 |
| New Untiled (3D + stage) | 23.29 GB | 3.44 s | 43.4 s | 逐字节一致 |
| Stage-aware (22G) | 18.96 GB* | 2.21 s | 42.23 s（compute） | 逐字节一致 |
| MIOpen Optimized | – | BLOCKED_TIMEBOX | – | – |
| Streaming (stage empty) | −2.5 GB | +11 ms | – | 逐字节一致 |
| Original Tiled 1536 | 10.15 GB | 11.33 s | – | 门禁失败（Tier R） |
| **Best 22GiB** | **18.96 GB** | **2.21 s** | **42.23 s compute / 46.08 s client（含重载）** | **逐字节一致** |
| **Best 16GiB** | **16.25 GB** | **2.21 s** | 43.2 s compute（无融合） | **逐字节一致** |

\* 最坏观测；矩阵/Soak 典型 17.8–17.9 GB。重载代价 ≈ +1.0 s/张（后续图片）。

## D. 科学创新

1. **T=1 CausalConv3d → 2D 特化**：What：把 T=1、kernel_t=1 的 3D 卷积按 2D 计算；Why：生产路径被分解成 vol2col+GEMM+col2im；Source：Wan 2.2 VAE 源码；Mechanism：消除 vol2col/复制；Result：−35% VAE、逐字节一致；Tier S；Memory 不变或更低；Portability：与架构无关；Upstream：ComfyUI 补丁可用。
2. **DiT 独占驻留 + 阶段释放**：What/Why：VAE 峰值主要是 DiT 常驻+分配器+MIOpen workspace；Mechanism：free_memory + stage empty_cache；Result：27.19→18.96 GB；Tier S；成本 +1 s/张；Upstream 价值：通用内存生命周期建议。
3. **RDNA3 INT8 Attention 边界测量**：76.7/100.1 TOPS + 7 个调度变体；提供 CTA_Q=64 一行 bitwise 改进；负结果明确“没有免费 2×”。

## E. Linux RX 7900 XTX Readiness

1. 是否有 22 GiB 内 2048² 候选？**是**（18.96 GB 最坏，17.8 典型）。
2. 完整 GPU Pipeline 耗时？单图 compute 42.23 s；连续生成 46.08 s/张（含 +1 s 重载与客户端开销）。
3. VAE 是否像素一致？**是**（untiled + T=1 conv2d，逐字节）。
4. 若不一致？不适用；tiled 不一致（Tier R）。
5. 是否需要重新调优？需要：attention 调度、MIOpen find-db、峰值字节、重载成本。
6. 目标设备还需：真实 XTX 上的 100×1024+20×2048 Soak、Bitwise 复验、Contract C。

## F. 科学闭包

72 张集 **未完成**：实际 20×1024 + 5×2048 + 5 混合，3 个冻结提示词，候选对基线 p2/p3 逐字节一致。全部轨迹：8/8 bitwise。Mutation：6/6 + 5/5。Soak：30/30、0 失败。Human Review：PENDING。BF16：Tier R。Exact-head CI：继承红基（99 Ruff + 1 继承测试失败；新文件 clean）。NFS：写入/读回已验证；重启恢复未跨容器验证。Contract C：NOT_ESTABLISHED。

## G. GitHub Delivery

* Repo: https://github.com/AIwork4me/qwen-image-rocm
* Branch: `mission/qir-kernel-1.2-attention-vae-scientific-closure`
* Draft PR: 见 `campaign/qir-kernel-1.2/GITHUB_DELIVERY_STATE.json` 的 `pr_url`
* 内容：Attention/VAE 源码补丁、Kernel Lab v2、bench/results、原始记录索引、数值/质量证据、负结果、迁移指南、上游补丁包、最终报告。
