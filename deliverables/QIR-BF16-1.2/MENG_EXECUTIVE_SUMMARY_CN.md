# 孟总执行摘要 — QIR-BF16-1.2-M2（A7 v2 科学准入与产品候选）

**日期**: 2026-12-12　**一句话**: A7 v2 attention 已完成全部 WSL2 科学准入（性能、数值、资源、
Shape、封装），**STRICT 变体与 v1 基线逐位相同且快 32%**；同机 F0 对照因您的产品仓库私有而
阻塞，Native Linux 验收工具已备好，只差您一键执行。

## 前两页必须回答的 12 个问题

**1. 哪些技术已经真实验证？**
A7 v2 Triton attention（三因子：软件流水/免掩码/exp2）在 12 个受监督实验
（E0001–E0012，零机器事故）中完成：八格因子消融、3 进程配对统计、编译期资源与 ISA
分析、严格数值链（ULP/确定性/极端输入/尾块/布局/最大工作点行抽样）。

**2. 哪些性能数据来自 WSL2 同机 A/B？**
下表全部（v1=同机自研基线，3 独立进程配对 t 检验）：

| 工作点 | v1 | v2-PERF | 加速比 | 95% CI | v2-STRICT |
|---|---:|---:|---:|---|---:|
| 1024² | 6.29ms | 5.15ms | 1.253× | [1.225,1.280] | 4.79ms |
| 1920×1088 | 28.15ms | 17.73ms | 1.643× | [1.597,1.689] | 18.64ms |
| 1536×2048 | 54.38ms | 38.82ms | 1.359× | [1.333,1.385] | 42.13ms |
| 2752×1536 | 121.02ms | 72.74ms | **1.668×** | [1.656,1.680] | 81.51ms |

**3. 哪些数据只是 Native Linux 历史参考？**
"vs F0 = 4.164/17.278/36.202/84.661ms" 的全部对比（跨平台，非同机 A/B，正式结论留 Native Linux）。

**4. A7 v2 相对 F0 的正式结论？**
**BLOCKED_BY_ASSET_ACCESS** —— 9zzg/moduoduo-Runtime-Image 与 Hardwear-Station-AMDTest
均私有，F0 源码（qwen_f0.py）从未物理获得（2.1 合同已记录 PENDING）。解锁三选一：
① 授权 AIwork4me 只读；② 提供 qwen_f0.py+F0 commit；③ 您直接跑
`release/native_linux/native_linux_benchmark.sh f0ab`（需一个暴露
`f0_attention(q,k,v)` 的挂钩文件）——这是最终正式路径。

**5. 数值准入状态？**
数学参考（fp32 分块 oracle）全链 PASS：rel_l2 2.2e-3（与 SDPA-math-bf16 1.66e-3 同量级
= bf16 概率舍入正常位）、零 NaN、逐位可复现、ULP p50=0/p95=3。
E0/E1（vs F0 行为参考）因 4 阻塞 → 正式等级 **E2**；但 **STRICT 变体（T4：只开软件流水）
与 v1 输出 100% 逐位相同**——这是不依赖 F0 的最强行为保证。

**6. Radiance 哪些 BF16 技术值得迁移？**
已迁移并有实证：软件流水家族（GPREV 思想的编译器版，−32%，本任务头条）。
已盘点 SOURCE_VERIFIED 待迁移：LDS pitch+1 staging、B-fragment 复用、宏 tile 8-wave
列切分、BTS SGPR 块表、fence 精简（见 RADIANCE_BF16_TECHNOLOGY_CENSUS.md）。
量化专属路径（IQ8R/K6/I8）按红线全部排除。

**7. GEMM 最终胜出实现？**
官方库（rocBLAS via torch.mm）在真实大 Shape 已 94–100 TFLOPS；TunableOp 逐 Shape
+6–12%（方阵/deep-K），**禁全域开关**；热启动 DB 增量调优 ~3min 可产品化
（product/tuning_database/）。hipBLASLt 直调/CK/Radiance 原生 GEMM = 未跑（优先级次于 attention 线）。

**8. 哪些融合技术可以使用？**
产品（ComfyUI 0.43.0）上游已融合 rms_rope/adaln/门控残差/SwiGLU——**我们不再重复优化**。
真实剩余机会：**QKV packed 投影**（3 GEMM→1，源码级确认产品是 3 个独立 Linear）+
5 GEMM/块的逐 Shape 调优。组合基准待 GPU 阶段。

**9. 单 Block 实际收益？**
未测（Block 重放框架就绪、算子候选全部就绪，组合实验排期在 AQ 线后）。
可用投影（PROJECTED，非实测）：以 RLG2752 attention 1.668× 与 attention 占块耗时
权重估算，单块约 −10~20% 量级——**待 Block 重放实测校准，不作为承诺**。

**10. 如何安装、启用、验收、回滚？**
见 QUICK_START_5MIN_CN.md。核心：`release/install.sh`（隔离目录拷贝，不碰产品）→
默认关闭，`QIR_A7V2_ENABLED=1` 逐调用启用 → `release/validate.sh` 验收 →
`release/rollback.sh` 删除目录即回滚。Native Linux 正式验收走
`release/native_linux/` 三件套。

**11. 哪些仍需 Native Linux 验证？**
F0 同机 A/B、真实产品 A/B（24/40 步 Protocol-P）、完整图像品质（逐像素+LPIPS 等）、
长稳队列、3 档未采样分辨率的真实 Shape 注册。

**12. 当前可以安全使用哪些组件？**
`product/attention/a7_v2`（科研准入完成、默认关闭、STRICT 可先行）+
`tuning_database`（TunableOp 热库）。其余（GEMM 自研/融合/VAE）未达准入。

## 组件准入总表

| 组件 | WSL2 性能 | 数值 | 独立安装 | Native Linux | 默认启用 |
|---|---|---|---|---|---|
| A7 v2 PERF (T7) | ✅ 4wp 配对显著 | E2 | ✅ | ❌ NOT_RUN | ❌ FALSE |
| **A7 v2 STRICT (T4)** | ✅ −32.5% | **逐位=v1** | ✅ | ❌ NOT_RUN | ❌ FALSE |
| TunableOp 调优 DB | ✅ 逐 Shape | E1 级(库不变) | ✅ | 需重测 | 手动按 Shape |
| QKV packed / FFN 组合 | ⏳ 待基准 | 待验 | — | — | — |
| Radiance 原生内核 | ⏳ 加载路径就绪 | — | — | — | — |
