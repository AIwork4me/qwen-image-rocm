# MISSION QIR-A7-FA2

## Real FlashAttention Competition, RDNA3 Performance Qualification & Scientific Verdict

# 0. Mission Charter

你现在担任 AMD ROCm GPU Kernel Performance Research Engineer、FlashAttention Research Engineer 和 Scientific Validation Engineer。

立即在当前 WSL2 + AMD Radeon RX 7900 XTX 真实硬件环境中执行本 Mission。

本次任务必须回答一个核心科研问题：

**在 AMD RDNA3 gfx1100 GPU 上，针对 Qwen-Image 2.1 BF16 Attention 的实际目标工作负载，我们自行研发的 A7 STRICT 和 A7 PERF，能否战胜当前真正的、具有竞争力的公开 FlashAttention 实现？**

必须通过真实 GPU 实验获得结论。

允许 A7 获胜，也允许 A7 落败。

禁止为了证明 A7 具有优势而选择较弱的竞争对手。

本 Mission 与孟总的私有 F0 FlashAttention 资产解耦，不得因无法访问 F0 而阻塞公开 FlashAttention 竞争。

---

# 1. Correct Previous Mission's Experimental Design

上一轮 MISSION QIR-A7-F0 已经完成：

- A7 STRICT 相对于 R0 的算子级几何平均加速：2.076×。
- A7 PERF 相对于 R0 的算子级几何平均加速：2.291×。
- A7 STRICT 相对于 R0 的 Block 级几何平均加速：1.371×。
- A7 PERF 相对于 R0 的 Block 级几何平均加速：1.413×。
- A7 STRICT 相对于 A7 v1 逐位一致。
- 四种产品目标分辨率的统计验证。
- 五个独立进程的性能测量。
- 部分 GPU 故障触发条件隔离及同步规避措施。
- F0 私有资产不可访问。

首先核验上述历史结果、实验源码及原始数据。

但 R0 是 ComfyUI sub_quad，并非真正的 FlashAttention 竞争基线。

本轮必须纠正这一实验设计缺陷。

严格禁止：

1. 再次以 A7 vs sub_quad 作为主要科研成果。
2. 将 A7 vs A7 v1 作为本轮竞争结论。
3. 将 PyTorch MATH SDPA 冒充 FlashAttention。
4. 将任意普通分块 Attention 冒充 FlashAttention。
5. 因 F0 私有仓库不可访问而提前结束 Mission。
6. 仅安装 FlashAttention 软件包，未实际运行 GPU kernel，却宣称已完成验证。
7. 在没有完成竞争排名前继续开发 A7 T8、T9 等优化版本。

本 Mission 优先完成 Evaluation Before Implementation。

---

# 2. Physical Hardware & Software Environment

主要实验平台：

- Windows Host + WSL2 Ubuntu。
- AMD Radeon RX 7900 XTX。
- Architecture：gfx1100 / RDNA3。
- Dedicated VRAM：24GB。
- 上一轮报告环境：
  - PyTorch 2.14.0+rocm10.2.0。
  - Triton 3.9.0。
  - HIP 7.17.26434。

必须重新通过实际命令核验当前版本，不得假定历史记录仍然成立。

研究仓库优先定位上一轮 QIR-A7-F0 所在仓库。

核查：

- Research branch：mission/qir-bf16-1.2-memory-bounded。
- Previous commits：675e424、227fe3b。
- missions/QIR-A7-F0/。
- E0022–E0037 实验账本。
- A7 STRICT T4。
- A7 PERF T7。
- GPU supervisor。
- GPU lease。
- Circuit breaker。
- Historical death-zone restrictions。

创建独立研究分支：

mission/qir-a7-fa2-real-competition

冻结 A7 STRICT 和 A7 PERF 的实现及配置，记录 SHA-256。

不得在正式竞争期间修改 A7 算法、精度、tile 或其他性能关键参数。

---

# 3. Mandatory FlashAttention Competitors

以下公开实现必须进入候选注册表。

## FA01 — Official Dao-AILab FlashAttention-2 CK

核心竞争对手，最高优先级。

官方仓库：

https://github.com/Dao-AILab/flash-attention

AMD ROCm 相关仓库：

https://github.com/ROCm/flash-attention

https://github.com/ROCm/rocm-libraries

https://github.com/ROCm/composable_kernel

研究并确认当前版本：

- CK / CK Tile 实际后端。
- RDNA3 gfx1100 forward 支持情况。
- BF16 支持。
- 实际目标 head dimension。
- 非 causal Attention。
- 不等长 Q/KV。
- 当前 ROCm 10.2.0 兼容性。
- 实际 WMMA 等 GPU 指令使用情况。

必须首先尝试官方支持的安装及构建路径。

若默认构建目标不包含 gfx1100，应查阅对应版本官方文档及构建系统，采用真实支持的架构配置完成构建。

禁止将其他架构的 code object 强制当作 gfx1100 使用。

必须获得以下证据：

- Source commit。
- CK dependency commit。
- Build configuration。
- Wheel / binary hash。
- Real GPU dispatch。
- BF16 forward correctness。
- 实际目标形状运行结果。

## FA02 — Official Dao-AILab FlashAttention-2 Triton

第二个核心竞争对手，与 A7 技术路线直接对应。

官方仓库：

https://github.com/Dao-AILab/flash-attention

AMD AITER：

https://github.com/ROCm/aiter

Triton：

https://github.com/triton-lang/triton

按照所选版本的官方文档，研究并验证：

- FLASH_ATTENTION_TRITON_AMD_ENABLE。
- AITER_USE_SYSTEM_TRITON。
- AITER dependency revision。
- Triton dependency compatibility。
- FLASH_ATTENTION_TRITON_AMD_AUTOTUNE。
- FLASH_ATTENTION_FWD_TRITON_AMD_CONFIG_JSON。

不得盲目照搬其他版本的环境变量。

尤其注意：部分 FlashAttention 安装方式可能替换当前 Triton。

必须使用隔离 venv 或其他可信隔离环境，禁止破坏现有 A7 研究环境。

完成：

- Official default configuration。
- Official autotuned configuration。
- gfx1100 GPU forward。
- BF16 numerical qualification。
- Full production-shape benchmark。

必须将官方 Triton FlashAttention 与 A7 STRICT/PERF 进行直接对比。

## FA03 — PyTorch Flash SDPA / AOTriton

官方仓库：

https://github.com/ROCm/aotriton

https://github.com/pytorch/pytorch

https://github.com/ROCm/TheRock

验证当前 PyTorch 安装包是否具备 gfx1100 对应的 AOTriton 资产。

核查：

- Architecture-specific wheel。
- AOTriton shared library。
- Compiled kernel assets。
- Torch HIP build configuration。
- Flash SDPA availability。

使用当前 PyTorch 版本实际支持的 API 强制选择 FLASH_ATTENTION。

例如，核查 torch.nn.attention.sdpa_kernel 和 SDPBackend.FLASH_ATTENTION 的实际接口。

正式测量必须禁用其他 Attention fallback。

若强制 FLASH_ATTENTION 后报错，应记录真实错误并开展有界兼容性诊断。

不得允许 MATH 或 EFFICIENT_ATTENTION 自动替代。

## FA04 — PyTorch Flash SDPA / CK

研究当前 PyTorch ROCm 构建是否提供 RDNA3 CK SDPA 支持。

核查：

- torch.backends.cuda.preferred_rocm_fa_library。
- TORCH_ROCM_FA_PREFER_CK。
- 实际 CK 编译状态。
- 当前 gfx1100 支持情况。

必须区分：

1. Dao-AILab FlashAttention-2 CK。
2. PyTorch Flash SDPA CK。

两者不是同一个调用路径，不得混淆。

若当前官方 PyTorch 构建不支持该配置，记录明确的源码或构建证据。

不要求为此无界重编译整个 PyTorch。

## FA05 — Independent RDNA3-optimized FlashAttention

调研真正针对 AMD RDNA3 进行优化的公开 FlashAttention-2 实现。

至少审阅：

https://github.com/Repeerc/flash-attention-v2-RDNA3-minimal

https://github.com/Repeerc/sd-webui-flash-attention2-rdna3-rocm

以及执行时能够发现的其他具备真实 GPU kernel 源码的成熟公开实现。

核查：

- BF16 forward 支持。
- RDNA3 WMMA。
- Online Softmax。
- Fused QK / PV。
- Non-causal semantics。
- 任意或目标 sequence length。
- 非等长 Q/KV。
- Head dimension。
- Padding / tail handling。
- 软件许可证。

只有与当前工作负载数学语义一致的实现才能参赛。

不得将仅支持 FP16、INT8、FP8 或近似 Attention 的实现直接纳入 BF16 主排名。

---

# 4. Phase A — Mandatory Backend Bring-up

任务：FAC00–FAC05。

这是本 Mission 的首要任务。

在正式性能实验之前，必须尽最大合理努力使真正的 FlashAttention 在当前 GPU 上实际运行。

按以下顺序推进：

1. FA01 官方 CK。
2. FA02 官方 Triton/AITER。
3. FA03 AOTriton。
4. FA04 PyTorch CK。
5. FA05 RDNA3 专用实现。

CPU 侧源码审查与构建可以合理并行，但 GPU 实验必须独占、串行、受监督运行。

针对每个候选执行：

- 官方文档审查。
- 源码架构支持审查。
- 依赖版本审查。
- 隔离环境安装。
- Architecture-specific build。
- Import test。
- 最小 GPU smoke test。
- BF16 correctness test。
- 实际 Attention shape qualification。

若出现安装或运行失败，依次完成：

第一层：官方安装配置检查。

第二层：依赖及 gfx1100 构建配置修复。

第三层：最小兼容性 patch。

每一层均保存原始日志及失败证据。

对于合理可修复的依赖、编译或 API 兼容问题，不能只尝试一次便判定不支持。

但必须采用有界尝试策略：

- 每个候选最多三轮有明确根因假设的修复。
- 默认每个候选构建与诊断预算不超过 90 分钟；在实验协议中冻结。
- 不进行无界版本遍历。
- 不进行盲目 GPU 重试。
- 若出现 GPU stall、aperture violation 或 host instability，立即遵循熔断协议。

兼容性 patch 不得改变算法、数学语义或计算精度。

若改变性能关键参数，必须作为独立参赛变体，不得冒充官方原始实现。

## Backend Admission Status

每个实现必须获得以下一种状态：

- QUALIFIED。
- PARTIALLY_SUPPORTED。
- BUILD_BLOCKED。
- ARCH_UNSUPPORTED。
- SHAPE_UNSUPPORTED。
- NUMERICAL_FAIL。
- GPU_SAFETY_BLOCKED。
- ENVIRONMENT_INCOMPATIBLE。

不得将 BUILD_BLOCKED 或 ARCH_UNSUPPORTED 描述为性能落败。

## Mandatory Competition Gate

至少一个独立于 A7 的真正公开 FlashAttention 实现，必须实际运行在 RX 7900 XTX 上，并完成至少一个有效的目标工作负载 A/B 实验，才能形成真实 FlashAttention 竞争结论。

完整竞争资格要求：

- 至少一个公开 FlashAttention 覆盖全部四个工作点。
- FA01、FA02 两条官方核心路线均经过实际准入尝试。
- 至少两个独立 kernel 实现参与正式竞争，作为优先完整目标。
- 若仅有一个公开实现可运行，则将结论范围限定为该实现。

如果最终没有任何真正的公开 FlashAttention 获得资格：

MISSION_STATUS = BLOCKED_NO_REAL_FLASHATTENTION_COMPETITOR

不得改用 sub_quad 完成主排名。

不得宣称 A7 已获得 FlashAttention 性能冠军。

---

# 5. Phase B — Authentic Kernel Dispatch Verification

任务：FAC06–FAC08。

每个获得资格的参赛后端必须证明真实执行了相应 GPU kernel。

记录：

- Python API entry point。
- Native extension path。
- Source repository。
- Source commit。
- Kernel symbol。
- Code object target。
- Compilation metadata。
- Actual dispatch metadata。
- BF16 input/output dtype。
- Accumulation dtype。
- GPU device placement。

使用当前 WSL2 环境支持的 profiler、HIP trace、PyTorch operator trace、Triton 编译记录及 GPU code object inspection。

若 profiler 受限，应组合独立证据进行验证。

必须排除：

- CPU fallback。
- PyTorch MATH fallback。
- 普通 QK matmul + softmax + PV matmul fallback。
- A7 自身被错误注册为公开基线。
- 两个名称不同的候选实际调用同一个 kernel。
- JIT 编译失败后隐式降级。
- 隐式降精度。

源码检查或 API 名称本身不足以证明真实 dispatch。

只有证据完整的 fused FlashAttention GPU 路径才能参与正式排名。

若多个参赛接口实际上调用同一个 kernel，应在报告中标记 shared implementation，不得虚增独立竞争对手数量。

---

# 6. Phase C — Frozen Production Workloads

任务：FAC09–FAC11。

复用上一轮 QIR-A7-F0 的四个冻结工作点。

| Workload | Resolution | Q length | KV length |
|---|---|---:|---:|
| BDU | 1024×1024 | 4096 | 4340 |
| UPL | 1920×1088 | 8160 | 9001 |
| BDA | 1536×2048 | 12288 | 12537 |
| RLG | 2752×1536 | 16512 | 18428 |

所有数值首先与历史 registry 和真实模型调用语义核验，不能只凭本表假定。

冻结：

- Batch size。
- Head count。
- Head dimension。
- Q/K/V shape。
- Q/K/V stride。
- Layout。
- BF16 dtype。
- Softmax scale。
- Mask。
- Non-causal semantics。
- Dropout = 0。
- Q/K/V SHA-256。

特别确认：

所有后端必须计算完全相同的数学函数。

若某个 FlashAttention 实现仅支持等长 Q/KV，不得截断或改变目标工作负载。

允许使用数学等价的 padding，但必须证明 padded tokens 不参与有效 Softmax 计算，且完整 padding、layout conversion、mask 和输出裁剪开销计入 Operator Latency。

## Workload Evidence Level

明确区分：

- D1：Synthetic shape。
- D2：真实产品 shape + 确定性生成 Q/K/V。
- D3：真实 Qwen-Image 去噪过程捕获 Q/K/V。

本轮必须完整完成 D2 四个工作点竞争。

如已有真实 D3 数据，直接复用并纳入独立资格验证。

如可通过已确认安全的 memory-bounded replay 获取真实 D3 数据，则优先增加。

禁止为获得 D3 语料进入此前已确认的 GPU 死亡域。

不得将 D2 描述为 D3。

额外构建独立 holdout corpus，用于数值与性能结论的独立复验。

---

# 7. Phase D — Head-to-Head Operator Competition

任务：FAC12–FAC16。

本阶段是 Mission 的核心。

所有已经通过 dispatch 资格的参赛者必须参与：

- A7 STRICT T4。
- A7 PERF T7。
- FA01。
- FA02。
- FA03。
- FA04。
- FA05。

R0 只允许作为历史锚或必要的测试框架校准，不参与真正 FlashAttention 冠军排名。

## FAC12 — Unified Benchmark Harness

构建统一接口。

所有参赛实现使用相同 Q/K/V。

分别测量：

1. Native kernel latency。
2. Complete operator latency。
3. Layout conversion overhead。
4. Padding overhead。
5. Workspace allocation。
6. Cold-start/JIT compilation cost。
7. Peak GPU memory。

主要竞争排名采用完整 Operator Latency。

禁止将 A7 的纯 kernel 时间与官方 FlashAttention 的完整 operator 时间比较。

必须提供两种计时口径：

- GPU Event elapsed time。
- Synchronized host wall-clock time。

单独报告 profiler instrumentation overhead，不得将 profiler 开启时的延迟混入正式性能样本。

## FAC13 — Fairness Track P

Production/default configuration competition。

对比：

- 冻结的 A7 STRICT。
- 冻结的 A7 PERF。
- 公开 FlashAttention 官方推荐生产配置。
- 官方默认或部署时实际采用的 autotune 策略。

不得人为禁用公开 FlashAttention 默认具备的优化能力。

不得为公开 FlashAttention 选择明显不适合 gfx1100 的弱配置。

## FAC14 — Fairness Track T

Tuned implementation competition。

在官方支持范围内，为公开 FlashAttention 提供合理、公平的调优机会。

记录：

- Search space。
- Candidate count。
- Compilation count。
- GPU tuning time。
- Tile configuration。
- num_warps。
- num_stages。
- Backend-specific configuration。

A7 本轮采用冻结冠军配置。

考虑到 A7 已经积累多轮历史调优，不能以“本轮搜索次数相同”为理由限制公开实现的正常官方调优能力。

先采用官方 autotune，再采用预注册的有界配置搜索。

不得修改公开实现算法来制造新的非官方变体，除非独立命名并单独排名。

调优集与最终资格验证集分离。

## FAC15 — Statistical Protocol

对每个正式 workload、每个参赛后端：

- 至少 5 个独立进程级实验单元。
- 每个实验单元至少 10 次 warm-up。
- 每个实验单元至少 30 次有效迭代。
- 正式测量前完成 JIT 与 autotune。
- GPU 单独占用。
- 采用随机化或平衡交叉顺序。
- 记录温度、时钟、功耗及可获取的 GPU 指标。

遵守历史安全规避要求，warm-up 与数值测试使用经过验证的同步边界。

计时口径在所有参赛者之间保持一致。

若参赛者位于不同隔离 venv：

- 固定 Windows driver、WSL2 kernel 和 ROCm runtime。
- 尽可能保持相同 PyTorch/Triton 版本。
- 采用交错进程测量。
- 必须披露软件栈差异。
- 如无法统一关键软件依赖，单独标记为 stack-specific comparison。
- 不得将软件栈差异直接归因为 kernel 算法差异。

统计：

- Median。
- Mean。
- P90。
- P95。
- Standard deviation。
- Coefficient of variation。
- Speedup。
- Latency reduction。
- Paired process-level CI95%。

必须以进程或配对实验单元为统计独立单位。

不得将单进程内部的重复迭代视为完全独立样本。

若条件安全且差距接近，扩展至至少 10 个独立实验单元，并增加跨会话复验。

## FAC16 — Operator Competition Ranking

输出完整绝对延迟及竞争矩阵：

| Workload | A7 STRICT | A7 PERF | FA-CK | FA-TRITON | FA-AOT | FA-SDPA-CK | FA-RDNA3 | Winner |
|---|---|---|---|---|---|---|---|---|

所有数值单位统一为 ms。

对每个真实 FlashAttention 对手计算：

Speedup = competitor latency / A7 latency。

分别报告：

- A7 STRICT vs FA-CK。
- A7 STRICT vs FA-TRITON。
- A7 STRICT vs FA-AOT。
- A7 PERF vs FA-CK。
- A7 PERF vs FA-TRITON。
- A7 PERF vs FA-AOT。
- A7 vs 其他通过资格的真实 FlashAttention。

不得只挑选 A7 获胜的后端作为最终基线。

必须确定每个工作点最强的公开 FlashAttention 对手。

---

# 8. Phase E — Independent Numerical Qualification

任务：FAC17–FAC20。

本阶段必须独立验证所有参赛实现的数值正确性。

FlashAttention 的数学等价性不代表不同实现之间逐位一致。

分别验证：

- A7 STRICT vs A7 v1。
- A7 STRICT vs FA-CK。
- A7 STRICT vs FA-TRITON。
- A7 STRICT vs FA-AOT。
- A7 PERF vs 所有公开竞争者。
- 所有参赛实现 vs 独立高精度数学参考。

高精度参考使用独立 FP32 或 FP64 实现。

对于超长序列，采用数学等价的分块计算或 online Softmax 参考实现，避免分配不可承受的 N×N 中间矩阵。

禁止截断有效 Attention 范围。

报告：

- Bitwise equality。
- Element mismatch ratio。
- Max absolute error。
- Relative L2 error。
- RMSE。
- Cosine similarity。
- Exact BF16 representable ULP distance。
- ULP distance histogram。
- NaN/Inf。
- Signed-zero。

## FAC18 — Historical Gate Audit

上一轮门禁存在从 mismatch ratio 改为带尺度下限的 1-ULP 越界率的修订。

必须独立审查。

明确区分：

1. 真正的 BF16 相邻浮点表示距离。
2. 带近零尺度下限的归一化绝对误差指标。

如果历史所谓 1-ULP 指标实际上不是标准 ULP distance，必须重新命名。

不得覆盖原始结果。

同时保留：

- Historical v1 results。
- Historical v2 results。
- Standard ULP results。
- Independent high-precision reference results。

正式竞争前冻结数值门禁。

不允许看到本轮某个参赛者的结果后，为使其通过而修改门禁。

如发现评测器存在明确数学或工程缺陷，保留旧协议及全部原始结果，版本化修复，并使用未参与校准的 holdout corpus 重新资格验证。

## FAC19 — Numerical Semantics

验证：

- 非等长 Q/KV。
- 尾块。
- Padding。
- 极端输入。
- Zero input。
- Large logits。
- Softmax scale。
- 非连续 layout。
- 重复运行确定性。

所有参赛实现必须保持相同 BF16 输入及输出语义。

不能通过降低计算精度获得主排名优势。

若某个实现存在不同的内部累加策略，应如实披露并通过统一数学参考门禁。

## FAC20 — Quality Classification

输出独立质量等级：

- BITWISE_EQUIVALENT_TO_NAMED_BASELINE。
- NUMERICALLY_QUALIFIED。
- NUMERICAL_FAIL。
- NOT_EVALUATED。

必须明确逐位一致是相对于哪个具体实现。

A7 STRICT 与 v1 逐位一致，不意味着与官方 FlashAttention 或 F0 逐位一致。

算子级数值正确性也不代表完整图像品质无损。

---

# 9. Phase F — Real-weight DiT Block Competition

任务：FAC21–FAC23。

复用上一轮已经通过 GPU 安全验证的 memory-bounded Block replay 机制。

加载真实 Qwen-Image 2.1 BF16 DiT Block 权重。

保持：

- 相同模型权重。
- 相同 hidden states。
- 相同 conditioning。
- 相同 RoPE。
- 相同 GEMM。
- 相同 QKV projection。
- 相同 Normalization。
- 相同 MLP/FFN。
- 相同 Residual。

唯一变量为 Attention backend。

至少覆盖：

- Block-0。
- 四个产品目标工作点。
- A7 STRICT。
- A7 PERF。
- 所有具有竞争力且已获得资格的真正 FlashAttention 实现。

若中间及末端 Block 权重能够通过安全的逐块加载方式获得，增加真实 Block 权重验证。

不得将单 Block 实验描述为完整 DiT。

测量：

- Attention subgraph latency。
- Whole Block latency。
- Layout overhead。
- Dedicated VRAM。
- Allocated/reserved GPU memory。
- Workspace memory。
- Block output numerical error。

采用与算子级一致的正式统计协议。

输出：

| Resolution | A7 STRICT | A7 PERF | FA-CK | FA-TRITON | FA-AOT | Other FA | Winner |
|---|---|---|---|---|---|---|---|

同时计算 Attention 优势向真实 Block 传递的比例。

使用真实 Attention 子图耗时占比进行 Amdahl 交叉验证。

不得将算子级加速倍率直接作为完整生图加速倍率。

---

# 10. Phase G — Performance Attribution

任务：FAC24–FAC26。

无论 A7 最终获胜还是落败，都必须给出有证据支持的性能原因。

比较 A7 与最强公开 FlashAttention 的实际实现差异：

- QK tile。
- PV tile。
- Work partitioning。
- Wavefront utilization。
- WMMA instruction usage。
- Register pressure。
- LDS allocation。
- Occupancy。
- Software pipelining。
- Vectorized memory access。
- Global memory traffic。
- Softmax reduction。
- Mask handling。
- Tail handling。
- Layout conversion。
- Workspace。
- Kernel launch count。

优先依据：

- Kernel source。
- Compiler metadata。
- GPU ISA。
- Code object resources。
- Profiler measurements。

不得仅根据源代码函数名称推测实际硬件指令。

如 profiler 在 WSL2 下无法获得某些指标，应标记 NOT_AVAILABLE。

不得编造 occupancy、memory bandwidth 或 WMMA utilization。

输出：

## Why A7 Wins

实际领先的 workload、具体性能来源及证据。

## Why A7 Loses

实际落败的 workload、具体瓶颈及证据。

## Where A7 Can Improve

基于真正竞争对手的结果提出下一阶段研发方向。

本轮不直接开展 T8/T9 性能优化。

先获得竞争结论，再决定后续研究。

---

# 11. Phase H — GPU Safety & Experiment Integrity

任务：FAC27–FAC29。

上一轮本机已经出现严重硬件/运行时故障，包括多次 GPU stall、aperture violation 和历史主机硬挂事件。

因此必须继承并加强已有安全纪律。

## GPU Safety

禁止：

- 并行执行多个 GPU benchmark。
- 进入已经确认的满驻留 DiT+VAE 死亡域。
- 无界异步 workload 提交。
- 熔断后继续自动排队执行。
- 未诊断故障便直接清除熔断。
- 无界 soak。
- 隐瞒失败记录。

必须先验证历史 supervisor 的 preflight 返回码修复。

增加故障注入测试，确保：

- Preflight failure 能阻止 GPU job 启动。
- Circuit breaker trip 能阻止后续任务。
- Failed job 不会被标记为成功。
- 退出码不会被 shell pipeline 吞掉。
- 旧锁或残留进程不会被误判为健康状态。

优先使用纯 CPU mock 验证监督器故障处理。

禁止为了测试熔断而故意制造 GPU 硬件故障。

## Stability Boundary

允许执行已经证明安全的单算子及 memory-bounded Block 重复实验。

不要求在本机执行此前已禁止的满模型压力测试。

增加同步后不再出现故障，只能证明当前规避措施有效，不能直接宣称已定位 GPU Runtime 的底层根因。

## Evidence Integrity

每个 GPU job 完成后立即保存：

- Raw measurements。
- Run ID。
- Command。
- Exit code。
- Backend hash。
- Workload hash。
- GPU health。
- Failure logs。
- Statistical eligibility。

全部失败尝试必须保留。

重要结果优先保存至已经验证的持久化存储。

---

# 12. Phase I — Scientific Ranking & Final Verdict

任务：FAC30–FAC32。

必须根据真实公开 FlashAttention 对手给出最终竞争结论。

在正式测量前冻结以下建议实用性能差异区间：

- A7 耗时降低至少 5%，且 CI 支持超过该门槛：实用性能领先。
- A7 耗时降低至少 10%，且 CI 支持超过该门槛：强竞争优势。
- 延迟比的等效性置信区间完全落在预注册的 ±5% 范围内：实用性能等效。
- A7 耗时增加至少 5%，且 CI 支持超过该门槛：实用性能落后。
- 其他情况：INCONCLUSIVE。

采用与配对统计设计一致的置信区间及等效性检验。

不能因普通显著性检验不显著，就宣称两个实现等效。

质量不合格的实现不得获得合格性能冠军。

## FAC30 — Per-workload Champion

针对每一个 workload：

- 最快合格公开 FlashAttention。
- 最快合格 A7。
- A7 与最强公开对手的绝对延迟差。
- A7 与最强公开对手的 Speedup。
- CI95%。
- 数值资格。
- 显存代价。
- 最终冠军。

## FAC31 — Overall Ranking

分别输出：

Ranking 1：Official default/production configuration。

Ranking 2：Official tuned configuration。

Ranking 3：Pure kernel performance。

Ranking 4：Complete operator performance。

Ranking 5：Real-weight DiT Block performance。

仅对共同支持的 workload 计算可比几何均值。

同时报告各参赛者对四个工作点的覆盖率。

不能通过删除自身不支持或性能较差的工作点获得综合冠军。

对于多个公开实现：

- 分别提供固定后端排名。
- 提供每个工作点最快公开实现组成的 best-of-public 性能上界。
- 明确后者属于理想组合上界，不代表某个单独后端的实际部署性能。
- 若提出可执行的 hybrid dispatch，必须另行测量其完整调度开销。

## FAC32 — Final Scientific Verdict

必须选择以下最符合证据的结论：

A. A7 STRICT 对已测试的最强公开 FlashAttention 具有全面竞争优势。

B. A7 STRICT 仅在部分 workload 获胜。

C. A7 PERF 获胜，但需要额外质量验证。

D. A7 与最强公开 FlashAttention 实用性能等效。

E. 公开 FlashAttention 优于 A7。

F. 仅获得局部竞争结果，无法完成综合排名。

G. 没有真实 FlashAttention 对手获得运行资格。

禁止将 G 描述为 Mission 成功。

禁止将 A、B、C 推广为已经战胜所有 FlashAttention 实现。

禁止将公开 FlashAttention 对比结论推广为已经战胜孟总的 F0。

---

# 13. Phase J — Product Relevance & Research Decision

任务：FAC33–FAC35。

根据本轮结果回答：

1. A7 是否值得继续研发？
2. A7 STRICT 是否值得进一步 Native Linux 验证？
3. A7 PERF 的额外收益是否值得承担质量验证成本？
4. 官方 FlashAttention 是否已经是更好的产品选择？
5. 哪些优化技术具有独立科研价值？
6. 是否存在值得贡献给 AMD ROCm、AITER、AOTriton 或其他上游社区的实现改进？

若 A7 落后于官方 FlashAttention：

- 不得回避负结果。
- 不得继续强调相对 sub_quad 的历史 2× 加速。
- 应根据源码及 profiler 证据定位真实差距。
- 给出明确的继续优化或停止研发建议。

若官方 FlashAttention 更快且数值合格，应明确将其列为孟总后续验证候选。

产品建议必须以真实竞争结果为依据。

WSL2 结果不能直接作为 Native Linux 产品准入证据。

完整 25/40 Steps E2E、生图质量、真实日产能及长期稳定性仍需独立验证。

鉴于当前机器的已知安全限制，本 Mission 不将这些实验设为公开 FlashAttention 算子与 Block 竞争的前置条件。

禁止为了补齐完整生图而违反已有安全限制。

---

# 14. Scientific Assets & Git Delivery

建立独立研究目录：

    missions/QIR-A7-FA2/
      MISSION.md
      EXPERIMENT_PROTOCOL.md
      ACCEPTANCE_GATES.json
      BACKEND_REGISTRY.json
      ENVIRONMENT_LOCK.json
      backend_builds/
      compatibility_patches/
      dispatch_evidence/
      workload_manifests/
      benchmarks/
      evaluators/
      raw_results/
      statistics/
      quality/
      profiler/
      incident_reports/
      reproduction/
      reports/
      delivery/

必须保存：

- 所有公开候选的 source commit。
- 安装及构建命令。
- 成功与失败日志。
- Environment manifests。
- GPU dispatch 证据。
- 正式实验原始样本。
- 数值比较结果。
- 统计脚本。
- 质量门禁。
- SHA-256 manifests。
- 最终科学裁决。
- 完整可复现脚本。

完成：

- 单元测试。
- Evaluator mutation tests。
- Supervisor regression tests。
- 实验账本核查。
- 原始数据完整性核查。
- Git commit。
- Research branch push。
- Remote HEAD verification。

不直接修改产品默认路径。

不未经批准合并生产分支。

---

# 15. Mandatory Final Reports

## Report 1 — Executive Summary

直接回答：

**A7 到底能不能打败真正的 FlashAttention？**

说明：

- 最强公开竞争对手是谁。
- A7 STRICT 是否领先。
- A7 PERF 是否领先。
- 哪些工作点领先。
- 哪些工作点落后。
- 是否存在显著显存代价。
- 是否值得继续投入研发。

## Report 2 — Backend Qualification

| Backend | Version | Commit | gfx1100 | BF16 | Real Dispatch | Coverage | Status |
|---|---|---|---|---|---|---|---|

## Report 3 — Full Operator Leaderboard

| Backend | 1024² ms | 1920×1088 ms | 1536×2048 ms | 2752×1536 ms | Geomean Rank | Quality |
|---|---|---|---|---|---|---|

## Report 4 — A7 vs Strongest FlashAttention

| Resolution | Best Public FA | Public FA ms | A7 STRICT ms | A7 PERF ms | STRICT Speedup | PERF Speedup | CI95% | Winner |
|---|---|---|---|---|---|---|---|---|

## Report 5 — Real DiT Block Leaderboard

| Backend | 1024² ms | 1920×1088 ms | 1536×2048 ms | 2752×1536 ms | VRAM | Quality | Rank |
|---|---|---|---|---|---|---|---|

## Report 6 — Numerical Quality Matrix

| Backend | Relative L2 | RMSE | ULP Distribution | NaN/Inf | Bitwise Reference | Verdict |
|---|---|---|---|---|---|---|

## Report 7 — Why A7 Wins or Loses

必须提供源码、实际编译结果、ISA 或 profiler 所支持的原因。

## Report 8 — Research Investment Decision

必须明确选择：

- CONTINUE_A7_RESEARCH。
- TARGETED_A7_OPTIMIZATION。
- USE_OFFICIAL_FLASHATTENTION。
- RETAIN_BOTH_FOR_SHAPE_DISPATCH。
- INSUFFICIENT_EVIDENCE。

提供选择依据。

## Report 9 — Remaining Product Qualification

明确区分：

- 本轮已取得的真实 FlashAttention 竞争证据。
- 孟总 F0 待验证事项。
- Native Linux 待验证事项。
- 完整生图质量待验证事项。

---

# 16. Execution Governance

立即开始执行 FAC00–FAC35。

本次要求一次性完成所有当前环境下安全、合法且可执行的任务。

不需要在每个阶段完成后向我询问是否继续。

优先级：

1. 让真正的公开 FlashAttention 运行起来。
2. 获得真实 GPU dispatch 证据。
3. 完成四个目标工作点的正式竞争。
4. 完成独立数值资格验证。
5. 完成真实权重 Block 竞争。
6. 输出竞争排名。
7. 分析获胜或落败的根因。
8. 交付科研结论及 Git 资产。

任何阶段发生局部阻塞，都必须继续执行其他独立任务。

不得因为 FA01 安装失败就停止 FA02、FA03、FA05。

不得因为 F0 私有资产无法获取而停止公开竞争。

不得仅提交安装计划、源码调研、benchmark 脚本或待执行任务作为 Mission 成果。

必须获得真实实验结果；若因环境或 GPU 安全限制确实无法获得，则给出完整阻塞证据与最小解除条件。

---

# 17. Definition of Done

只有满足以下条件，才能标记 COMPLETE：

- FA01 与 FA02 均经过真实、充分且有界的准入尝试。
- 至少一个真正的独立公开 FlashAttention 实现完成四个正式工作点。
- A7 STRICT/PERF 与真实公开对手完成 Head-to-Head 对比。
- 实际 GPU kernel dispatch 得到验证。
- 公平默认配置及合理调优配置获得验证。
- 正式性能统计完整。
- 独立数值资格验证完整。
- 真实权重 Block 对比完成。
- 科研排名明确。
- 原始证据持久化。
- Git 交付完成。
- 所有关键结论具有明确适用范围。

若仅覆盖部分工作点或缺少 Block 证据，标记 PARTIAL，并报告已经成立的局部结论。

若无真正 FlashAttention 对手运行成功，标记 BLOCKED。

F0、Native Linux 和完整图像生成的外部待验证事项不影响本轮公开竞争 Mission 的独立完成，但不得据此宣称产品质量无损或生产就绪。

---

# 18. Final Instruction

本轮任务的价值，在于确定 A7 在真正的 FlashAttention 技术体系中的竞争力。

不要再告诉我 A7 比 sub_quad 快多少。

我要知道：

**在 RX 7900 XTX 上，面对 Dao-AILab 官方 FlashAttention-2 CK、官方 Triton/AITER FlashAttention，以及其他经过资格验证的高性能 FlashAttention 实现，A7 到底排名第几、领先或落后多少、为什么，以及是否值得继续研发。**

即使 A7 全面落败，也是一项有价值的科研结论。

必须坚持 Evaluation Before Implementation。

立即执行。
