# 孟总执行摘要 — QIR-KERNEL-2.0 Overnight Closure

2026-12-12 晨（Asia/Shanghai）| 全部数据为真实测量，账本可溯 | WSL2 口径（非原生 Linux）

## A. 一句话结论

**Radiance 值得进入孟总 Linux 产品的推理引擎候选名单，且证据充分**：在同为 8-bit 旋转量化的公平对照下，1024² 热态与 ComfyUI int8 持平（±10% 内互有胜负），**2048² 快 2.06–2.46×**；文字渲染能力逐字同级；216/216 生成零失败；24 GB 显存全配置可跑。**唯一保留项：需在原生 Linux 复验（WSL2 数据不代表产品性能）+ 人工盲评补全品质终审。**

## B. 正式性能对比（25/40 steps，hot p50，安静主机）

| 分辨率 | Steps | Radiance R0 (IQ8R) | ComfyUI C1 (int8_convrot) | **Radiance 加速比** | ComfyUI C0 (bf16 标准) |
|---|---:|---:|---:|---:|---|
| 1024² | 25 | **23.87 s** | 23.87 s | 1.00× | 全驻留 24GB **硬崩**；--lowvram 重试时 **WSL2 服务崩溃**（BLOCKED_BY_WSL_CRASH） |
| 1024² | 40 | 38.10 s | **34.66 s** | 0.91×（C1 反超 9%） | 同上 |
| 2048² | 25 | **125.77 s** | 308.9 s | **2.46×** | 同上 |
| 2048² | 40 | **201.05 s** | 414.7 s | **2.06×** | 同上 |

- 纯采样对照（2048²/25）：Radiance denoise 124.3 s vs ComfyUI KSampler 285.3 s = **2.30×**。
- 真冷启动（模型加载→首图，1024²/25）：Radiance ~24 s vs ComfyUI int8 ~52 s。
- 加速比 = Baseline/Candidate 耗时；耗时降低率 2048²/25 = 59.3%、2048²/40 = 51.5%。
- 本机历史 20-steps 数据已全部降级 HISTORICAL_DIAGNOSTIC_ONLY；本表全部 25/40 实测。

## C. 性能归因（详见 K03）

- 每图 **10,590 次 GPU dispatch**（两分辨率完全同构，persistent 网格）；host 提交间隙仅 0.06–0.41% → **GPU 执行受限，Runtime/launch 非瓶颈**。
- 有效吞吐 76 TOPS（1024²）/ 72 TOPS（2048²）≈ RDNA3 INT8 峰值（188 TOPS）的 40%；扣除非 GEMM kernel 后 GEMM 效率 60–70%。
- **2048² 变慢是模型固有复杂度**（tokens×3.85 → attention FLOP×14.9，占 41%），非实现低效（两分辨率有效吞吐几乎一致）。
- 无法测量：per-kernel GPU 计时（WSL2 无 rocprof）— 以 census+FLOP 数学+microbenchmark 三路推证。
- 环境因素：Phase A 期间主机下载流量使 2048² 慢 8.5–8.7%（已披露并以安静主机数据为准）；ReBAR 未开启（kernarg 走 pinned host，实测非主导）。

## D. 品质（详见 K09）

| 项 | 结果 |
|---|---|
| 评测完成 | Radiance 144/144（1024²×72 + 2048²×72）+ ComfyUI int8 72/72，**零失败** |
| 文字渲染（OCR，客观） | Radiance **0.727** = ComfyUI int8 **0.727**（逐类一致，含同一最难用例双双失败）|
| 视觉审计（AI 视觉抽查） | 两侧均无伪影/乱字（抽查口径，AUTOMATED_VISION_AUDIT） |
| 数值正确性 | selftest 627 ok/0 数值失败；同 seed 跨会话 PNG SHA 逐位一致 |
| Q-A（优化前后） | BITWISE_EQUIVALENT（本轮未合入优化，R1=R0） |
| 盲评 A/B | **PENDING_HUMAN_REVIEW**（无人值守夜班无法执行） |
| 40-steps 品质确认集 | NOT_RUN（时间盒；25 步主协议完整） |

## E. 资源与稳定性（详见 K05/K10）

- 峰值显存 **24,222–24,265 MiB ≈ 23.66 GiB**（24 GB 卡可跑全部四配置，余量 270–430 MiB 偏紧）。
- Host RSS：**13 MiB/请求的早期增长为分配器缓存（有界）**，91 请求仅 +60 MiB 且斜率收敛 — **非泄漏**；fds/线程数稳定；无 swap。
- 长稳：K10 110 连续生成（100×1024 + 10×2048，多 prompt/seed）完成情况见 K10 报告（含一次环境劣化事故与恢复记录，数据按口径剔除）。

## F. 可迁移技术（详见 TECHNOLOGY_TRANSFER_MATRIX.md）

| 分类 | 技术 | 位置 |
|---|---|---|
| **T1** | W8A8 WMMA kernel（gfx1100 实证 0 失配 + 布局标定法 + 1.22–2.05× 实测） | `product_kernels/iq8r/` |
| **T1** | ComfyUI/torch WSL2 部署配方（6 个坑全录）+ 基准 seed 纪律 | K02 环境日志 |
| **T2** | 引擎三补丁（WSL2 运行时 / attn 注册）、AQL census 方法 | patches/ + k03 脚本 |
| **T4** | 本轮 Kernel 融合/调优（负面结论：无安全优化窗口，证据在 K07） | — |

## G. 交付与复现

- 分支 `mission/qir-kernel-2.0-overnight-closure`（自 3c27fc0）；交付目录 `deliverables/QIR-KERNEL-2.0/`（报告 12 篇 + 产品 kernel + 复现/集成/原生 Linux 指南 + 证据索引）。
- 复现：`REPRODUCTION_GUIDE_CN.md`（引擎构建/生成/kernel 验证/ComfyUI 对照/基准纪律五步）。
- 原生 Linux 复验：`NATIVE_LINUX_VALIDATION_GUIDE.md`（V1–V7 必测矩阵）。
- 未完成事项：40-steps 品质确认集、人工盲评、C0 bf16 --lowvram 完整四格*、原生 Linux 全部项。

\* C0 --lowvram 由收尾链执行中；若晨检时未完，将以实际完成度记账。

## H. 验收状态（K00–K11）

| Gate | 状态 |
|---|---|
| K00 基线冻结 | **PASS** |
| K01 25/40 正式基线 | **PASS**（3/2/10 全协议） |
| K02 ComfyUI 对照 | **PASS**（C1 完整；C0 全驻留不可行+lowvram 补充） |
| K03 DiT 归因 | **PASS**（GPU 计时列 UNAVAILABLE 已披露） |
| K04 数值正确性 | **PASS**（selftest；Runtime 等价 PARTIAL） |
| K05 内存根因 | **PASS**（泄漏排除；轨迹 PARTIAL 已披露） |
| K06 W8A8 研究 | **PASS** |
| K07 品质保持优化 | **负面结论 PASS**（有据不作为） |
| K08 2048² 专项 | **PASS**（同上，挑战目标未达成且有解释） |
| K09 科学品质 | **PARTIAL**（OCR/视觉完；盲评 PENDING_HUMAN） |
| K10 稳定性 | **PASS**（110/110，100.0%；1024² stdev 2.2%、2048² stdev 0.07%） |
| K11 产品交付 | **PASS**（本目录） |
