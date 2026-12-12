# MISSION QIR-A7-F0 — Pre-Registered Experiment Protocol (v1, FROZEN)

冻结时间：2026-12-12 18:30 (+08:00)，在任何 QAF 竞争性测量开始之前。
本文件一经冻结，门禁阈值不得因任何后验结果调整（任务书 §2.4）。

## 0. 竞争问题与诚实声明

核心问题：A7 Triton FlashAttention 相对孟总产品 F0 FlashAttention 是否有可重复、
统计显著、质量可接受且值得产品集成的性能优势。

**已知前置状态（QAF03 将重新核实）**：F0 源码自 QIR-BF16-1.2-M2 起即为
BLOCKED_BY_ASSET_ACCESS（9zzg 私有仓库 + AIwork4me 无授权）。若复核仍阻塞：
- F0_HEAD_TO_HEAD = BLOCKED；
- 本 Mission 的一切实测对比对象只能是 **F0_PROXY_PUBLIC_SUBQUAD（=R0，ComfyUI
  sub_quad 公开路径忠实移植）** 与历史跨平台 F0 参考线（仅引用，不冒充实测）；
- 不得输出任何"A7 优于 F0"的实测比例结论。

## 1. 平台与安全边界（不可协商）

- WSL2 Ubuntu-24.04 / kernel 6.18.58.1-microsoft-standard-WSL2 / RX 7900 XTX gfx1100 24GB。
- **死亡域禁令**（host-gpu-hang-risk 记忆 + SAFETY_POLICY v2）：满驻留 bf16 DiT
  （≥13GB）+ 采样后 VAE 解码组合绝对禁止 → **Phase 5 全部 E2E 生图、Phase 4 的
  Full DiT Step、Phase 9 的 2h 满载 stress 在本机一律 BLOCKED_BY_HOST_HARDNESS**。
- 全部 GPU 工作走 memory_supervisor preflight→worker→ledger 流程，
  env 配方 `HSA_ENABLE_DXG_DETECTION=1 ROCPROFILER_REGISTER_ENABLED=0`，
  stage ≤ research-8g，单实验墙钟 ≤10min，实验间冷却 ≥10s，GPU 进程串行。
- rocprof 默认禁用（IMA 前科）；dispatch 证据用 Triton 编译缓存 + 内核元数据 +
  调用计数探针等非注入手段。

## 2. 后端定义（冻结）

| 后端 | 定义 | 源 |
|---|---|---|
| F0 | 孟总产品基线 | **BLOCKED_BY_ASSET_ACCESS（待 QAF03 复核）** |
| F0_PROXY_PUBLIC_SUBQUAD (R0) | ComfyUI 0.43.0 sub_quad 忠实移植，product_free_mib=5120, safe_chunk_score_mib=512（保守安全块尺寸，对 R0 偏慢 → 加速比结论偏保守） | research/final_campaign/public_attn_port.py |
| A7 STRICT | factorial T4 = (E=0, M=0, stages=3)，逐位 ≡ v1（E0012 100% 锚） | research/attention_lab/triton_fa_factorial.py |
| A7 PERF | factorial T7 = (E=1, M=1, stages=3) | 同上 |
| A7 v1 (anchor) | factorial T0 = (E=0, M=0, stages=2)，语义锚 + 逐位基准 | 同上 |

共同 tile 配置：BLOCK_M=128, BLOCK_N=64, num_warps=8（M2/E0008 冠军配置，冻结）。

## 3. 工作点（4 产品分辨率 ↔ 5 真实 shape）

| Mission R | 分辨率 | Workpoint | B,H,D | Q | KV | 数据来源 |
|---|---|---|---|---|---|---|
| R1 | 1024×1024 | BDU1024 | 1,32,128 | 4096 | 4340 | 历史 U-06 真实 workflow |
| R2 | 1920×1088 | UPL1920 | 1,32,128 | 8160 | 9001 | 历史真实 |
| R3 | 1536×2048 | BDAportrait | 1,32,128 | 12288 | 12537 | 2048×1536 历史（token 数与 1536×2048 同为 12288） |
| R4 | 2752×1536 | RLG2752 | 1,32,128 | 16512 | 18428 | 历史真实（PRIMARY） |

数据等级披露：**D2（真实 shape/layout + 固定种子合成值；块级用真实 block-0 权重）**。
真实数值捕获（early/mid/late timestep × early/mid/late block，QAF07）需要满模型
denoising 循环 = 死亡域 → 本机 BLOCKED_BY_HOST_HARDNESS，D3 采集留孟总侧
（既有 S03.4 工具 + NATIVE_LINUX_VALIDATION_GUIDE）。合成值用 torch randn 固定
种子（seed=20261212）+ D2 布局；数值结论以此披露为限。

## 4. 算子级协议（QAF09–QAF12）

- 独立进程数 P=5；每进程内每 (workpoint × backend)：warmup 10 + timed 30，
  HIP Event 逐迭代对夹 + 逐迭代 synchronize；样本全量落盘。
- 进程内顺序：固定种子随机交织（R0 于首尾各测一遍 r0_a/r0_b 探测时钟漂移）；
  进程间顺序由 run_id 派生的置换决定，避免固定 F0→A7 顺序偏差。
- 统计：mean/median/P90/P95/std/CV + **按进程分块的配对 bootstrap（B=10000，
  95% CI）**；同进程重复不视为独立样本。
- 冷启动（JIT 编译）单独计一次，不进稳态。
- Layout/前处理开销计入 Operator Latency（A7 需 (B,N,H,D)→(B,H,N,D) 转置时计时
  从产品布局输入开始；R0 本就接受产品布局）。
- 数值正确性（QAF11）：每工作点 vs attn_chunked_ref（fp32 分块在线 softmax，
  GPU 有界参考）；报告 rel_l2/max_abs/mean_abs/RMSE/cosine/NaN-Inf/mismatch
  count & ratio（对 bf16 收窄参考）/bitwise-vs-v1/signed-zero。三层对照：
  STRICT/PERF vs R0；各后端 vs 数学参考；STRICT vs v1 逐位。
- 验收门禁见 ACCEPTANCE_GATES.json。

## 5. 块级协议（QAF13–QAF15）

- 真实 Qwen-Image-2.1 bf16 DiT block-0 权重（分片安全读取，512MiB/块，E0018 法），
  单 Block 前向重放：唯一变量 = attention backend；GEMM/Norm/FFN 全部同栈。
- 后端 {R0, A7 STRICT, A7 PERF}（+packed 变体不属本 Mission 范围，不测）。
- P=5 进程 × warmup 10 + timed 30，协议同 §4。
- 输出误差传播：block 输出 rel_l2 vs R0 输出（R0 为参照锚而非真值；真值判断以
  attention 子图 fp32 参考为准）。
- Full DiT step / 连续多 Block：BLOCKED_BY_HOST_HARDNESS（满驻留禁令）。
- Amdahl（QAF15）：块内 attention 时间占比实测；Full-Step/E2E 外推仅作"理论上限"
  报告并显式标注 DERIVED_NOT_MEASURED。

## 6. E2E 与质量门禁（QAF16–QAF23）

- QAF16–QAF19（288 张图矩阵）：BLOCKED_BY_HOST_HARDNESS；产出可执行适配器与
  协议供孟总 Native Linux 执行（复用 release/native_linux/f0ab_compare.py 思路）。
- QAF20 F0 自身确定性基线：BLOCKED（无 F0）。
- QAF21 Tier S（vs F0 bitwise）：BLOCKED（无 F0）；vs v1 bitwise 已有 E0012 锚，
  本轮复测。
- QAF22 Tier A 图像级指标：BLOCKED（无 E2E）；算子级数值门禁（预注册）：
  rel_l2 ≤ 3e-3（对 fp32 参考，与 R0 同量级或更优）、NaN/Inf = 0、
  mismatch ratio ≤ 0.15%（bf16 收窄语义内）、cosine ≥ 0.9999。
- QAF23 根因分析：PERF 与 STRICT 的差 = E 因子（exp2 语义等价重排）+ M 因子
  （免掩码主循环）——E0011 ISA 证据在案，本轮复引并复核。

## 7. 公平性与归因（QAF24–QAF26）

- Track P：A7 用冻结冠军配置；R0 用其产品参数（product_free_mib=5120 模拟产品
  剩余显存）——双方均为"各自产品形态"。R0 的 safe_chunk 上界使其偏慢，已在结论
  中作为保守性披露。
- Track T：双方 tile/块尺寸均不重搜（预算对称为零，如实记录）；E0009 三因子搜索
  空间与 E0011 静态资源证据作为 A7 侧调优历史完整披露。
- QAF25 归因仅引用实际编译产物证据（E0011 .hsaco→ISA），本轮复核 STRICT/PERF
  两配置的静态资源指纹（compile-only，不新增满载）。
- QAF26 回归：非连续 D 维输入 guard、尾块、prefix、极端值、短序列退化探针重测。

## 8. 稳定性与复现（QAF30–QAF32）

- QAF30 满载版（20 连续生图 + 2h stress）：BLOCKED_BY_HOST_HARDNESS。
  替代（预注册）：微基准域 soak——全 4 工作点 × {STRICT,PERF} 连续循环 ≤8min，
  记录 NaN/显存增长/延迟漂移/温度。此为 kernel 级稳定性证据，不等价产品稳定性。
- QAF31：新进程独立复现单工作点核心数值 + 配对性能点；产品包 CPU 回归测试；
  evaluator mutation tests（数值/NaN/Inf/shape/dtype/图像字节/signed-zero 扰动
  必须被检出）。
- QAF32：NATIVE_LINUX_VALIDATION_PENDING；交付 qualification 脚本与清单。

## 9. 统计定义（QAF27，冻结）

Speedup = base_lat / cand_lat；Latency reduction = 1 − cand/base；
吞吐提升 = base/cand − 1。汇总用几何均值 + 各分辨率原始值。
无真实业务分辨率分布 → 几何均值不声称等于孟总业务平均收益。

## 10. 预注册裁决规则

- 主排名口径：块级 warm 稳态 p50 配对加速比（vs R0 proxy），CI95 下界 >1 且
  点估计 ≥ 1.02 才可判"该 shape 获胜"。
- 产品准入（vs F0）：因 F0 BLOCKED，本轮**最高只能授 Tier B（Research Only /
  Linux-transfer candidate）**；Tier S/A 的 F0 对照门禁全部 OPEN，留孟总侧
  native_linux f0ab 套件关闭。此为规则性结论，非实验结果。
- 任何 OOM/崩溃/NaN 新增 → 对应配置该 shape 失格并留档。
