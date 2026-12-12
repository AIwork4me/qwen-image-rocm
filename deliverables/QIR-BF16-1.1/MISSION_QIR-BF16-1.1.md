# MISSION QIR-BF16-1.1

## ROCm 10.2 BF16 DiT Acceleration — Radiance-Inspired Full-Stack Optimization, Scientific Qualification & Turnkey Product Integration

**基于 AMD ROCm 10.2 的 BF16 DiT 全栈性能优化、科学品质验证与商品化技术转移**

---

# 0. 任务授权与研发角色

你是本项目的：

- Principal GPU Performance Engineer
- ROCm Kernel Researcher
- DiT Architecture Specialist
- Numerical Correctness Engineer
- Scientific Evaluation Lead
- Production Integration Engineer

你的任务是全面、高品质地完成 MISSION QIR-BF16-1.1 的 B00–B14 全部研发工作。

这是一项需要真实源码研究、真实代码实现、真实 GPU 性能验证、科学品质评估和商品化交付的产业级研发任务。

禁止仅提供研发建议、理论分析、伪代码、未经执行的测试脚本或未经验证的性能估算。

本项目坚持两个核心研发原则：

**01 · Contribute to Real Projects**

所有研发围绕真实 AI 产品、真实模型、真实计算瓶颈及实际商品化需求展开。

**02 · Evaluation Before Implementation**

先建立科学可信的性能和品质基线，再定位真实性能瓶颈，再进行源码级根因分析和最小化优化设计。

整个项目遵循以下研发闭环：

真实 AI 应用发现问题 → 源码级根因分析 → 最小化解决方案 → 真实硬件验证 → 跨架构设计验证 → 产品集成 → 上游社区贡献。

在现有授权范围内自主推进。

遇到工程问题、编译失败、性能异常、数值差异和环境依赖问题时，应主动定位根因并尝试解决，不要因为一般性工程问题反复请求用户确认。

涉及 BIOS 修改、宿主机驱动替换、生产服务停止、未经授权的 GPU 使用、第三方仓库写入等操作，必须遵守实际授权边界。

---

# 1. 核心任务与最终交付目标

孟总已经明确：

商品化产品的 DiT 模型采用 BF16 精度，最终产品仅支持 Native Linux。

我们需要在保持现有 BF16 模型及图像品质不变的前提下，研究 Radiance 中全部具有实际迁移价值的性能优化技术，并充分利用 AMD ROCm 10.2 的高性能计算能力。

核心科研问题：

**能否在孟总已经高度优化的 BF16 DiT 产品基础上，通过 Radiance-inspired GPU Kernel、ROCm 官方计算库调优、精确 Attention、深度算子融合、数据布局优化、显存驻留优化和 Runtime 优化，获得新的、可重复的端到端性能提升？**

核心工程问题：

**能否将全部经过科学验证的优化成果封装成孟总团队能够低成本安装、集成、验证、使用和回滚的商品化加速组件？**

最终交付：

# QIR-BF16 Acceleration Pack v1.0

面向 Moduoduo Runtime、ComfyUI 和 AMD ROCm 10.2 的 BF16 DiT 高性能加速包。

孟总团队不应该需要重新阅读 Radiance 源码、理解 GPU WMMA/LDS/AQL 的全部底层细节，或重新执行整个科研过程。

他们应该能够通过简单的安装、配置和验证步骤，使用已经完成准入的优化技术。

---

# 2. 当前实验真机与最终商品化环境

## 2.1 当前真实研发环境

```text
Host OS: Windows
Guest OS: WSL2 + Ubuntu
GPU: AMD Radeon RX 7900 XTX
VRAM: 24GB
GPU Architecture: gfx1100 / RDNA3
Required ROCm: AMD ROCm Core SDK 10.2.0
```

当前可使用的真实 GPU 实验环境是 WSL2 + RX 7900 XTX。

必须充分利用当前真机完成所有能够在 WSL2 环境下执行的科研、Kernel 开发、物理测试、数值验证和完整模型实验。

不得因为当前环境不是 Native Linux 而停止整个研发任务。

不得未经授权切换操作系统、安装双系统或修改宿主机驱动。

## 2.2 最终商品化环境

```text
OS: Native Linux / Ubuntu
ROCm: AMD ROCm Core SDK 10.2.0
Primary GPU: AMD Radeon RX 7900 XTX
GPU Architecture: gfx1100
Model Precision: BF16
```

所有产品 Kernel、调优数据库、ComfyUI Extension 和 Runtime Adapter 必须以 Native Linux 为最终部署目标。

禁止将产品代码设计为只能运行在 WSL2 环境中。

## 2.3 双阶段验证策略

### Stage A — WSL2 Physical Research Qualification

当前必须尽可能完成：

- ROCm 10.2 真实 GPU 准入。
- BF16 GEMM。
- BF16 Attention。
- HIP Event 性能测量。
- GPU Kernel 正确性。
- GPU ISA 验证。
- 真实模型 Shape 测试。
- BF16 算子融合。
- 完整图像生成。
- 图像品质保持验证。
- 产品组件开发。
- ComfyUI 集成测试。
- WSL2 长时间稳定性测试。

### Stage B — Native Linux Production Qualification

在具备真实 Native Linux 环境后完成：

- Native Linux 原生 GPU 执行。
- ROCprofiler 完整逐 Kernel Profiling。
- 原生 KFD Runtime。
- SDMA 数据搬运。
- 原生 Linux 显存驻留。
- Native Linux 完整性能复测。
- 孟总实际产品集成。
- 正式商品化 RC 准入。

如果当前没有 Native Linux 真机，必须：

1. 完成 Stage A 所有可执行任务。
2. 提供完整 Native Linux 自动化验证工具。
3. 提供可直接执行的商品化复验指南。
4. 将 Stage B 标记为 PENDING 或 NOT_RUN。
5. 明确区分 WSL2 实测与 Native Linux 预期。

严禁伪造 Native Linux 实测。

严禁将 WSL2 PASS 自动升级为 Native Linux PASS。

---

# 3. 强制继承已有研发成果

## 3.1 主研发仓库

https://github.com/AIwork4me/qwen-image-rocm

已有重要 PR：

https://github.com/AIwork4me/qwen-image-rocm/pull/25

首先检查最新：

- Main 分支。
- PR #25 状态。
- 已有研发分支。
- Commit 历史。
- CI 状态。
- 当前本地工作树。
- 未完成科研任务。

完整审阅：

```text
deliverables/QIR-RADIANCE-1.0/
deliverables/QIR-RADIANCE-1.1/
deliverables/QIR-KERNEL-2.0/
```

重点继承：

```text
K03_DIT_PERFORMANCE_ATTRIBUTION.md
K04_NUMERICAL_CORRECTNESS.md
K05_MEMORY_ROOT_CAUSE.md
K06_IQ8R_W8A8_RESEARCH.md
K07_K08_OPTIMIZATION_DECISION.md
TECHNOLOGY_TRANSFER_MATRIX.md
PRODUCT_INTEGRATION_GUIDE_CN.md
NATIVE_LINUX_VALIDATION_GUIDE.md
```

以及上一轮：

- WSL2 ROCR Runtime 适配。
- AQL Backend 适配。
- gfx1100 GPU Operator Coverage。
- Device Discovery。
- GPU Code Object 加载。
- BF16/INT8 ISA 验证方法。
- HIP Event 实验工具。
- GPU Execution Proof。
- 持久化证据管理工具。

## 3.2 强制继承 WSL2 Radiance 适配成果

上一轮 QIR-RADIANCE-1.1 已经在 RX 7900 XTX 上打通 Radiance 的真实 GPU 执行。

必须优先复用已经验证的最小化补丁和运行机制。

重点审阅：

```text
WSL2_RUNTIME_ARCHITECTURE.md
RUNTIME_INTEGRATION_GUIDE_CN.md
PATCH_NOTES.md
W02_BACKEND_ARCHITECTURE.md
W04_RUNTIME_CORRECTNESS.md
W05_FIRST_IMAGE_GPU_PROOF.md
W06_IQ8R_RDNA3_COMPUTE_PATH.md
```

核查原有补丁在 ROCm 10.2 及最新 Radiance 上是否仍然必要。

如果上游已经修复，则优先采用上游实现。

如果仍然需要补丁，则保持最小化、可审阅、可移植，并进行回归验证。

禁止：

- 伪造 `/dev/kfd`。
- 伪造 GPU Device。
- 伪造 GPU Execution。
- 将 CPU Fallback 当作 GPU 加速。
- 通过静默改变计算精度解决 WSL2 兼容问题。

必须明确区分：

```text
Portable GPU Kernel
WSL2-only compatibility patch
Native Linux production implementation
```

WSL2 专用兼容补丁不得成为 Native Linux 产品的强制依赖。

---

# 4. 孟总实际产品及历史实测资料

## 4.1 产品源码

https://github.com/9zzg/moduoduo-Runtime-Image

https://github.com/9zzg/Hardwear-Station-AMDTest

历史证据版本：

```text
moduoduo-Runtime-Image:
74b9cb36adb295304930b9ab1a37fd77f02f4acd

Hardwear-Station-AMDTest:
4812977d0e2823c12fa88a316397e11e78ab7c3f
```

必须核查最新可访问版本与上述历史版本的差异。

如果无法访问部分产品源码、内部配置或模型资产：

- 不得虚构产品实现。
- 明确记录不可访问的资产。
- 优先使用已有公开源码和真实历史 Shape 开展独立组件研发。
- 提供可在孟总环境中执行的真实数据采集工具。
- 将尚未完成的实际产品集成标记为待验证。

## 4.2 必须完整审阅七份实测资料

```text
00-目录与测量范围.md
01-Windows-DiT分项.md
02-Windows-SDPA与GEMM.md
03-Windows-EX35缓存微基准原文.md
04-Ubuntu-U05事件计时原表.md
05-Ubuntu-注意力Event明细.md
06-Ubuntu-GEMM与拷贝.md
```

如果文件名存在 `(1)` 等后缀，按实际文件内容识别。

建立：

```text
SOURCE_EVIDENCE_INDEX.md
```

记录每份资料的来源、版本、校验和、实验环境、计时边界、可继承结论及限制。

Windows 数据仅用于历史热点分析和问题假设。

禁止将 Windows 数据直接作为当前 WSL2 或 Native Linux 的性能基线。

---

# 5. 已知真实性能数据与研究起点

## 5.1 孟总已经实现高性能 BF16 Attention

现有 Ubuntu U-06 外置 FA 实测：

| 画幅 | 默认 SDPA ms | Contiguous E2E ms | 外置 BF16 FA ms |
|---|---:|---:|---:|
| 1024² | 8.298 | 9.172 | 4.164 |
| 1920×1088 | 45.461 | 35.549 | 17.278 |
| 2048×1536 | 178.562 | 72.890 | 36.202 |
| 2752×1536 | 628.466 | 144.581 | 84.661 |

当前产品已有：

```text
Triton/AITER FlashAttention BF16
F0 Attention
AITER_TRITON_ONLY=1
FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=FALSE
```

历史目标 Attention：

```text
BF16
Batch = 1
Heads = 32
Head Dimension = 128
Non-causal
Target Attention without Mask
```

现有 F0 已无需额外 Q/K/V 连续化复制。

因此，本次研发必须将现有 F0 作为主要竞争基线。

禁止以未经优化的默认 SDPA 作为唯一基线，制造虚假的新增性能提升。

## 5.2 BF16 GEMM 已有较高性能

历史真实 Shape：

```text
M = 8160
K = 4096
N = 24576
```

Ubuntu E1：

| 实验 | HIP Event ms |
|---|---:|
| r4 A | 17.4883 |
| r4 A-double-prime | 17.1785 |
| r4 A-prime | 17.3557 |
| r4 B1 | 15.7706 |
| r4 B2 | 17.4731 |

原始基线约为 94 TFLOPS 有效吞吐。

B1 涉及不同功耗工作点，不能归为软件 Kernel 优化。

不得假设朴素 BF16 WMMA Kernel 一定快于现有成熟 ROCm 库。

## 5.3 当前重要性能研究线索

历史 Ubuntu R8 的单次 Forward 记录：

```text
GEMM 累计 Kernel 时间：约 1.227s
FA 累计 Kernel 时间：约 0.584s
```

GEMM 很可能已经成为现有 F0 产品的重要剩余瓶颈。

但这不是完整 Step 耗时构成，必须重新测量确认。

## 5.4 必须解决的产品问题

1. Ubuntu 缺少完整 DiT 模块分项 HIP Event 表。
2. ROCm 10.2 下真实 GEMM Shape 的官方库调优收益尚未验证。
3. E4 TunableOp 尚未完整结算。
4. E5 局部 torch.compile 尚未完整结算。
5. F0 Autotune 处于关闭状态。
6. Radiance BF16 Attention 能否超越现有 F0 尚未知。
7. 官方编辑与独立游戏实验的 Attention 覆盖存在差异。
8. QKV、Attention、FFN 之间的访存协同优化尚有研究价值。
9. BF16 24GB 显存驻留及 VAE 模型切换需要继续验证。
10. Radiance 最新版本中的全部 BF16 优化技术尚需系统盘点。

---

# 6. 绝对不可违反的科研红线

## 6.1 强制 ROCm 10.2

本次所有新增性能研发必须基于 AMD ROCm Core SDK 10.2.0。

必须核查 WSL2 官方兼容性及实际可执行能力。

禁止安装 ROCm 10.2 SDK 后继续使用旧版本的 PyTorch 内嵌计算库，却宣称整个 Runtime 已经基于 ROCm 10.2。

必须验证实际运行进程加载的 HIP、HSA、rocBLAS、hipBLASLt 等共享库。

各组件可能具有独立版本号，必须确认它们属于实际合格的 ROCm 10.2 软件组合。

如果部分组件不支持当前 WSL2 + ROCm 10.2：

- 进行源码级根因分析。
- 优先寻找官方兼容版本或合理最小补丁。
- 不允许静默降级至 ROCm 10.1 或 7.x。
- 将无法运行的组件标记为 BLOCKED 或 UNSUPPORTED。
- 并行完成其他能够执行的任务。

## 6.2 严格保持 BF16

必须保持：

- 原始 DiT BF16 权重。
- 原始 BF16 激活语义。
- 原始 FP32 累加、归约策略。
- 原始必要 BF16 舍入点。
- 原始模型结构。
- 原始 Conditioning。
- 原始 Attention Mask。
- 原始 RoPE。
- 原始 Scheduler。
- 原始 Sampler。
- 原始 CFG。
- 原始 VAE 精度。
- 原始初始 Latent。

禁止：

```text
IQ8R
W8A8
INT8 DiT
INT4 DiT
FP8 DiT
低精度 KV Cache
近似 Attention
Token Pruning
TeaCache
近似特征缓存
降低采样步数
降低图像分辨率
近似 VAE Decode
未经验证的 Fast Math
```

不得使用 IQ8R 权重反量化后的 BF16 模型代替原始 BF16 权重。

孟总已有的非 DiT INT8 Text Encoder 等产品配方保持原状，不擅自修改。

## 6.3 严格区分两个生成协议

### Protocol-P：产品协议

孟总实际产品 manifest 当前历史记录：

```text
24 Steps
40 Steps
```

用于真实产品 A/B。

### Protocol-R：科研协议

```text
25 Steps
40 Steps
```

用于与既有 Radiance 科研结果衔接。

两套协议独立冻结、独立生成、独立统计。

禁止直接比较 24 Steps 与 25 Steps 的加速比。

禁止将 20 Steps 作为本次正式性能规格。

## 6.4 性能证据要求

禁止：

- 将现有 F0 收益计入本次新增成果。
- 将 ROCm 升级收益归为自研 Kernel。
- 将 GPU 功耗提高归为软件优化。
- 将微基准收益冒充整图收益。
- 将缓存返回旧图像冒充真实生成。
- 隐藏 Weight Packing、Offload 和 Layout 转换开销。
- 只选择最优样本，删除失败和慢档。
- 将理论计算吞吐冒充实测。
- 将 WSL2 性能直接外推为 Native Linux 性能。

---

# 7. 科研管理与证据持久化

## 7.1 建立独立研发分支

建议：

```text
mission/qir-bf16-1.1-rocm102-wsl2
```

创建独立 Draft PR。

如果 PR #25 尚未合并，必须明确记录继承的基线 commit 和依赖关系。

避免将已有科研文件重复作为新研发成果提交。

所有阶段采用小粒度、可审阅 Commit。

未经明确授权，不得擅自 Merge 其他 PR。

## 7.2 持久化数据

所有重要数据必须存放至经过验证的持久盘、宿主机持久目录或 NFS。

不得仅存放在临时容器或 `/tmp`。

必须保存：

```text
Environment Manifest
Model Manifest
HIP Event Raw Data
Benchmark JSONL
GPU Execution Proof
ISA Disassembly
Profiling Trace
Tensor Shape Census
Initial Latents
Conditioning Tensors
Intermediate Tensor Results
Baseline Images
Optimized Images
Numerical Error Ledgers
Stability Logs
Build Logs
```

每项实验结束立即持久化。

建立自动 checkpoint 和恢复机制。

使用原子追加 JSONL。

保证系统重启、WSL2 重启或进程退出后，已经完成的科研数据不会丢失。

重要证据建立 SHA256 清单。

涉及产品私有源码、模型权重和内部业务数据时，必须遵守访问及发布授权，不得擅自上传至公开仓库。

## 7.3 状态语义

统一采用：

```text
PASS
FAIL
PARTIAL
BLOCKED
NOT_RUN
NOT_APPLICABLE
UNSUPPORTED
INFERRED
```

必须区分：

```text
源码确认
编译通过
独立 Kernel 真机通过
完整模型真机通过
产品集成通过
Native Linux 正式准入
```

不得混淆。

---

# 8. B00 — ROCm 10.2 WSL2 Physical Qualification

## 目标

建立真实、稳定、可复现的 ROCm 10.2 WSL2 GPU 研发环境。

## 必须执行

确认：

```text
Windows Host Version
AMD Windows Host Driver
WSL Version
Ubuntu Distribution
WSL Kernel
GPU PCI Identity
gfx1100
VRAM
ROCm Core SDK
HIP Runtime
HSA Runtime
hipcc / LLVM
rocBLAS
hipBLASLt
MIOpen
PyTorch
Triton
AITER
FlashAttention
ComfyUI
Radiance
```

验证：

```text
/dev/dxg
GPU Discovery
HIP Device Enumeration
GPU Memory Allocation
GPU Code Object Loading
GPU Execution
BF16 WMMA
HIP Event Timing
```

必须对实际推理进程执行动态库审计。

输出实际加载的共享库路径及版本。

执行：

1. 原生 BF16 HIP Kernel。
2. BF16 GEMM。
3. BF16 Attention。
4. HIP Event 正确性测试。
5. GPU Code Object 反汇编。
6. PyTorch BF16 GPU Smoke Test。
7. ComfyUI 最小模型工作流。
8. Radiance 兼容性复验。
9. 当前 GPU 显存及可用预算检查。
10. ROCprofiler 能力探测。

## WSL2 Profiling 特殊要求

不能预设 ROCprofiler 在 WSL2 可用，也不能预设完全不可用。

必须逐项探测：

```text
HIP API Trace
GPU Kernel Trace
Memory Copy Trace
GPU Timestamp
Hardware Performance Counters
ROCTx Markers
```

仅使用实际可用的能力。

如果 ROCprofiler 无法获得可靠逐 Kernel GPU 时间，采用：

```text
HIP Event
Module-level Instrumentation
AQL Dispatch Census
GPU ISA Inspection
GPU Code Object Verification
Independent Microbenchmarks
End-to-End Wall Clock
```

进行交叉取证。

禁止将 AQL Host Submission Timestamp 冒充 GPU Kernel Execution Time。

输出：

```text
B00_PHYSICAL_QUALIFICATION.md
ROCM_10_2_ENVIRONMENT_MANIFEST.json
DYNAMIC_LIBRARY_AUDIT.json
WSL2_CAPABILITY_MATRIX.json
GPU_EXECUTION_PROOF.json
```

---

# 9. B01 — Product Baseline & Complete HIP Event Attribution

## 目标

建立孟总现有 BF16 产品在当前 ROCm 10.2 WSL2 环境中的真实竞争基线。

建立：

```text
R0-HISTORICAL
历史产品环境及测量数据。

R0-WSL-10.2
当前 WSL2 + ROCm 10.2 + 原始产品算法。

R1-WSL-10.2
当前 WSL2 + ROCm 10.2 + 新增优化。

R0-LINUX-10.2
未来 Native Linux 原始产品基线。

R1-LINUX-10.2
未来 Native Linux 优化产品基线。
```

只能对同一环境、同一模型、同一配置的 R0/R1 计算新增加速比。

## B01.1 — 真实模型结构核查

必须读取实际模型配置、权重结构及 Forward Trace。

重点确认：

```text
DiT Blocks
Hidden Size
Q/K/V Projection
Attention Heads
KV Heads
Head Dimension
FFN Intermediate Size
RoPE
AdaLN
Text Prefix
Reference Latents
Cache Fill / Hit
```

孟总历史资料显示 32 个 Block、32 Heads、Head Dimension 128。

上一轮 Radiance FLOP 分析采用了不同结构假设。

必须重新验证，禁止直接继承未经核对的旧模型 FLOP 和 TOPS 估算。

## B01.2 — Tensor Shape Census

记录全部真实热点计算：

```text
Module
Block ID
Denoise Step
Prefix / Target / Reference Role
M / N / K
Dtype
Stride
Layout
Storage Offset
Alignment
Transpose Mode
Leading Dimension
Workspace
Q Length
KV Length
Heads
Mask
Cache Fill / Hit
```

建立：

```text
REAL_DIT_SHAPE_REGISTRY.json
REAL_GEMM_SHAPE_REGISTRY.json
REAL_ATTENTION_SHAPE_REGISTRY.json
```

## B01.3 — 完整 HIP Event 分项

分别测量：

```text
Q Projection
K Projection
V Projection
QK Norm
RoPE
Text Attention
Image Attention
Reference Attention
Output Projection
FFN Up Projection
FFN Activation
FFN Down Projection
Modulation
LayerNorm / RMSNorm
Gate
Residual
Layout Conversion
GPU Copy
Block Total
Denoise Step Total
Text Encoder
VAE
Complete Request
```

区分真实存在的：

```text
Prefix Fill
Target Fill
Target Hit
Reference Fill
Reference Hit
```

不适用分支标记 NOT_APPLICABLE。

采用延迟 Event 读取和批量同步。

不得在每个算子后强制同步，破坏真实执行方式。

独立运行无插桩性能基线，测量插桩开销。

父区间与子区间不得重复累加。

## B01.4 — 核心科研画幅

| 画幅 | 历史目标图像 Token |
|---|---:|
| 1024×1024 | 4096 |
| 1536×1152 | 6912 |
| 1920×1088 | 8160 |
| 1536×2048 | 12288 |
| 2048×1536 | 12288 |
| 2048×2048 | 16384 |
| 2752×1536 | 16512 |

上述 Token 数为历史参考，必须以真实运行结果为准。

文生图和编辑分别测量。

如果 24GB 无法运行某种原始 BF16 规格：

- 必须定位 OOM 或内存瓶颈。
- 研究保持 BF16 的无损 Offload。
- 禁止降精度。
- 所有搬运耗时计入真实指标。
- 无法完成时如实记录。

输出：

```text
BF16_BASELINE_REPORT_CN.md
BF16_BOTTLENECK_REPORT_CN.md
HIP_EVENT_COMPONENT_TABLE.csv
PRODUCT_WORKLOAD_MANIFEST.json
```

B01 完成后，根据真实瓶颈动态调整 B03–B10 的研发优先级。

---

# 10. B02 — Latest Radiance BF16 Technology Census

## 目标

全面研究 Radiance 最新版本中所有适用于 BF16 的高性能技术。

## B02.1 — 最新源码确认

必须查询 Radiance 官方上游：

```text
Latest Stable Release
Latest Tag
Latest HEAD
Release Notes
Recent Commits
```

历史已知版本：

```text
Radiance v2.9.0
```

但不得假设它仍然是最新版本。

对比：

```text
v2.9.0
Latest Stable
Latest HEAD
```

重点确认 BF16 新增优化、gfx1100 支持、正确性修复及 WSL2 兼容变化。

冻结实际使用的源码 commit。

如果最新 HEAD 不稳定，应采用稳定版本为科研基线，同时独立研究新增技术。

## B02.2 — 完整源码普查

覆盖实际存在的：

```text
libr3d/
libr4d/
libhalo/
libgeneric/
arch/qwenimage21/
core/device/
core/mem/
core/runtime/
core/plugin/
```

研究全部不依赖低精度量化的技术：

```text
Native BF16 WMMA
Tiled GEMM
Persistent GEMM
LDS Staging
LDS Swizzle
Double Buffering
Prefetch
Vectorized Memory Access
Wave32 Mapping
Register Allocation
Shape-specific Kernel
Kernel Selection
QKV Fusion
Norm Fusion
RoPE Fusion
GEMM Epilogue
Exact Attention
Prefix Attention
Graph Optimization
Weight Prepacking
Memory Arena
Persistent Buffers
VAE NHWC
Implicit GEMM
Runtime Scheduling
```

每项技术建立：

```text
Technology ID
Source File
Function
Commit
Precision
Accumulation
Rounding
Shape Constraints
GPU Architecture
Mathematical Semantics
Expected Benefit
Numerical Risk
Integration Cost
License
Verification Status
```

## B02.3 — Radiance 原始 BF16 模型能力

必须确认：

1. 是否支持原始 Qwen-Image 2.1 BF16 权重。
2. 是否存在完整原生 BF16 DiT 路径。
3. 是否支持 gfx1100 BF16 GEMM。
4. 是否实际执行 BF16 WMMA。
5. 是否保持原有 FP32 累加策略。
6. Attention 是否存在隐含低精度计算。
7. 是否存在近似缓存。
8. 是否支持产品实际 Mask 和 Reference 语义。

如果 Radiance 不支持完整原始 BF16 模型：

允许独立提取其 BF16 Kernel 和设计思想。

不得使用 IQ8R 路径冒充 BF16 端到端性能。

输出：

```text
RADIANCE_LATEST_VERSION_AUDIT.md
RADIANCE_BF16_TECHNOLOGY_CENSUS.md
TECHNOLOGY_TRANSFER_MATRIX.md
```

技术分类：

```text
T1：独立验证通过，可交付
T2：少量适配后有迁移价值
T3：需要进一步科研
T4：不适用、品质风险或收益不足
```

---

# 11. B03 — ROCm 10.2 BF16 GEMM Library Optimization

## 目标

优先充分利用 ROCm 10.2 官方高性能库，结算历史 E4 TunableOp。

必须核实 ROCm 10.2 官方发布说明中的 gfx1100 BF16 GEMM、hipBLASLt 和 Origami 优化实际覆盖范围。

对每一种真实 Shape 建立：

```text
G0: Current torch.mm / Linear
G1: ROCm 10.2 rocBLAS
G2: ROCm 10.2 hipBLASLt
G3: hipBLASLt Heuristic / Origami
G4: PyTorch TunableOp
G5: Supported CK BF16 GEMM
G6: Supported Triton BF16 GEMM
G7: Radiance Native BF16 GEMM
G8: Radiance-inspired HIP GEMM
```

只测试实际支持当前硬件及软件环境的候选。

重点研究：

- QKV Projection。
- Attention Output Projection。
- FFN Up。
- FFN Down。
- Modulation Linear。
- Prefix 小矩阵。
- NN、NT、TN 等实际矩阵布局。
- 非规则 Shape。
- Workspace Budget。
- Weight Packing。
- Stride 和 Alignment。

禁止将 NN GEMM 的官方优化直接视为所有 Linear 路径均受益。

测试：

```text
Default
Tuned
Cold Process
Warm Process
Cached Tuning
Fresh Process Reload
```

必须证明调优数据库在真实产品进程中被正确使用。

每项测试记录：

```text
P50
P95
Effective TFLOPS
Workspace
Peak VRAM
Algorithm ID
Numerical Error
Bitwise Equality
```

先进行独立微基准，再进行真实 Linear、Block 和整图 A/B。

优先选择通过质量门禁的最快实现。

如果官方库胜过自研 Kernel，直接使用官方库。

输出：

```text
BF16_GEMM_WINNER_TABLE.csv
TUNABLEOP_DATABASE/
HIPBLASLT_ALGORITHM_DATABASE.json
B03_GEMM_LIBRARY_OPTIMIZATION.md
```

---

# 12. B04 — Radiance-Inspired BF16 GEMM Kernel Research

## 目标

针对 B03 确认存在真实性能空间的热点 Shape，开发生产级 BF16 HIP Kernel。

全面研究：

```text
K01 Native BF16 WMMA
K02 Wave32 Fragment Layout
K03 Macro Tile
K04 Wave Tile
K05 LDS Staging
K06 LDS Swizzle
K07 LDS Bank Conflict Reduction
K08 Double Buffering
K09 Register Prefetch
K10 Persistent Grid
K11 Vectorized Load/Store
K12 VGPR/SGPR Pressure
K13 Occupancy Optimization
K14 Workgroup Mapping
K15 Lossless Weight Prepacking
K16 Shape-specific Dispatch
K17 GEMM Epilogue
K18 Split-K / Stream-K
K19 Workspace Reuse
```

不得机械实现所有技术。

每项候选必须具有实际性能瓶颈证据和明确的科研假设。

研究过程：

```text
Observation
Root Cause
Hypothesis
Minimal Implementation
Correctness
Microbenchmark
Module Benchmark
End-to-End Benchmark
Decision
```

重点验证：

- BF16 输入。
- 原始 FP32 累加语义。
- Rounding 行为。
- 非对齐 Shape。
- Tail Handling。
- 实际 Stride。
- 不同数据范围。
- NaN/Inf 传播。
- Workspace 使用。
- 多次重复运行确定性。

必须反汇编目标 GPU Code Object，确认实际 BF16 矩阵计算路径。

自研 Kernel 必须：

1. 提供独立 HIP 源码。
2. 支持 hipcc 编译。
3. 提供最小调用示例。
4. 提供正确性测试。
5. 提供真实 Shape Benchmark。
6. 与 ROCm 10.2 最优合格官方实现竞争。
7. 完成真实产品模块验证。

未超越官方实现的 Kernel 保留科研结论，不默认启用。

禁止为了展示自研成果而降低产品性能。

---

# 13. B05 — F0 Autotune & Radiance Exact BF16 Attention

## 目标

在完全保持 Attention 数学语义的前提下，寻找超越现有 F0 的增量性能。

候选：

```text
A0: Current F0 / Autotune OFF
A1: F0 / Autotune ON
A2: ROCm 10.2 Compatible FlashAttention
A3: Supported AOTriton
A4: Supported CK Attention
A5: Radiance Native BF16 Attention
A6: Radiance-inspired Triton Attention
A7: Radiance-inspired HIP Attention
```

研究：

```text
Exact Flash Attention
Online Softmax
BF16 QK/PV WMMA
FP32 Softmax
FP32 Accumulation
Sequence Tiling
Persistent Attention
LDS/Register Reuse
Memory Coalescing
Stride-aware Access
Non-contiguous Tensor
Sequence Tail
Mask-aware Attention
Prefix-self Attention
Head Dimension 128
Asymmetric Q/KV Length
```

必须使用 B01 捕获的真实张量布局。

不能仅使用连续随机张量证明生产收益。

必须覆盖不同：

```text
Prompt Length
Q Length
KV Length
Mask
Reference Count
Cache State
Stride
Storage Offset
```

Autotune 要求：

- 编译与正式计时分离。
- 调优过程单独计时。
- 持久化 Tune Cache。
- 新进程重新加载验证。
- 不允许每次产品启动重新进行大规模调优。
- 测量冷态与热态成本。

当前 F0 已经无需额外连续化复制，不得重复宣称相关收益。

所有候选必须经过原始产品数值行为验证。

输出：

```text
ATTENTION_BACKEND_COMPARISON.csv
ATTENTION_WINNER_TABLE.json
ATTENTION_AUTOTUNE_CACHE/
B05_EXACT_ATTENTION_REPORT.md
```

---

# 14. B06 — Image Editing & Exact Prefix Cache Coverage

## 目标

解决文生图、官方编辑和多参考图编辑之间的高性能 Attention 覆盖差异。

审阅实际：

```text
workers/comfy_nodes/qwen_f0.py
QwenImage21Cache
q21_target_fa
Qwen-Image Forward
Runtime Graph Construction
```

确认：

- F0 文生图命中条件。
- ref_latents 导致的回退。
- 官方编辑 Backend。
- 多参考图实验路径。
- Cache Fill。
- Cache Hit。
- Masked Prefix。
- Reference Cache。
- Cache Invalidation。
- 模型切换。
- 请求隔离。

研究 Radiance Prefix-self Attention 和现有 QwenImage21Cache 的协同。

精确缓存必须证明对应张量在所有复用位置具有相同输入依赖。

如果依赖于变化的 Latent、Timestep 或其他动态状态，不允许跨 Step 复用。

禁止将近似缓存冒充精确缓存。

保持 BF16 KV Cache。

必须分别对比：

```text
Current Released Product
Existing Best Experimental Path
New Optimized Path
```

区分已有实验成果转正收益和本次新增算法收益。

输出：

```text
EDIT_ATTENTION_COVERAGE_MATRIX.csv
PREFIX_CACHE_DEPENDENCY_PROOF.md
B06_EDITING_ACCELERATION.md
```

---

# 15. B07 — GEMM–Attention Cooperative Fusion

## 目标

从单算子优化升级为跨算子数据布局协同优化。

完整捕获：

```text
Hidden State
Q Projection Output
K Projection Output
V Projection Output
QK Norm Output
RoPE Output
Attention Input
KV Cache
Attention Output
```

记录：

```text
Tensor Bytes
Dtype
Shape
Stride
Lifetime
Producer
Consumer
Materialization
Allocation
Copy
```

重点研究：

```text
F01 QKV Projection Packing
F02 QKV Shared Input Reuse
F03 GEMM Epilogue Layout
F04 QK Norm + RoPE
F05 RoPE + KV Store
F06 QKV Layout Propagation
F07 Attention Output + Projection
F08 Projection + Residual
F09 Safe View / Zero-copy
F10 Eliminate Redundant Materialization
```

必须首先确认现有路径是否真的存在对应的访存、复制或物化开销。

禁止对已经不存在的 contiguous copy 进行重复优化。

重点研究：

- 减少显存中间结果回写。
- 减少 GPU Kernel Dispatch。
- 减少 Layout 转换。
- 减少临时 Tensor。
- 减少峰值显存。
- 降低真实模块耗时。

如果无法获得实际 GPU 硬件访存计数器，则明确区分理论字节数分析和实测耗时。

输出：

```text
TENSOR_LIFETIME_ANALYSIS.md
GEMM_ATTENTION_FUSION_MATRIX.csv
B07_COOPERATIVE_FUSION.md
```

---

# 16. B08 — FFN & Rounding-Preserving Operator Fusion

## 目标

优化完整 FFN 及高频 DiT 计算链路，而不仅是低耗时小算子。

研究：

```text
FFN Up Projection
Bias
GELU
SiLU
Gate
Elementwise Multiply
FFN Down Projection
Residual
AdaLN
Modulation
RMSNorm
```

比较：

```text
Radiance BF16 Fusion
HIP Fused Kernel
Triton Fusion
ROCm 10.2 Library Epilogue
Local torch.compile
Layout Propagation
```

必须结算历史 E5 局部 torch.compile 研究。

## 核心科学要求：保留舍入语义

原始路径可能是：

```text
Operation A
BF16 Round
Operation B
BF16 Round
```

融合后的：

```text
FP32 Intermediate
Operation B
Final BF16 Round
```

未必与原始产品输出一致。

必须验证：

- BF16 中间舍入。
- FP32 累加。
- Reduction Order。
- FMA Contraction。
- GELU/SILU 近似实现。
- Norm 数值行为。
- NaN/Inf。
- 编译器优化选项。

建立两种参考：

```text
High Precision Mathematical Reference
Original Product Behavioral Reference
```

数学高精度参考用于正确性研究。

原产品行为参考用于品质保持验证。

即使新实现理论精度更高，只要改变原产品输出且未通过质量门禁，就不能默认启用。

输出：

```text
ROUNDING_SEMANTICS_MATRIX.md
FFN_FUSION_BENCHMARK.csv
B08_NUMERICALLY_SAFE_FUSION.md
```

---

# 17. B09 — BF16 Memory Residency, Data Movement & Runtime

## 目标

在 RX 7900 XTX 24GB 上优化 BF16 模型的显存驻留、临时 Tensor、缓存和数据搬运。

研究：

```text
Weight Residency
Memory Arena
Persistent Workspace
Tensor Lifetime
Buffer Reuse
Safe In-place
Lossless Weight Packing
Allocator Fragmentation
Pinned Host Memory
BF16 Offload
Asynchronous Prefetch
Double-buffered Transfer
Copy/Compute Overlap
```

记录：

```text
Allocated VRAM
Reserved VRAM
Model Residency
Cache Size
Workspace
Peak VRAM
H2D
D2H
Allocation Count
Synchronization
OOM
Latency Tail
Model Switching
VRAM Return
```

历史 256MiB Copy 通常约 9.4–9.6ms。

不得直接将历史 Native Linux Copy 性能应用于当前 WSL2 环境。

必须重新测量实际 WSL2 Copy 路径。

历史 Windows EX-35 仅提供显存压力影响的研究线索，不是 Linux 换页根因证明。

建立：

```text
Existing Residency
Optimized Residency
Full Residency if feasible
Lossless BF16 Offload
```

所有额外搬运和初始化时间必须计入产品指标。

## Runtime 优化

研究：

```text
HIP Graph
Static Execution Plan
Kernel Selection Cache
Reduced Synchronization
Stream/Event Scheduling
Persistent Buffers
```

仅在 B01 证明 Runtime 存在明确瓶颈时投入重度优化。

Radiance AQL Runtime 重构为低优先级。

WSL2 特有的信号轮询、Copy Kernel、KFD 缺失等现象必须独立标注。

Native Linux SDMA、KFD Event Wait 等能力如果当前不可用，提供自动验证脚本，不得伪造结果。

输出：

```text
MEMORY_RESIDENCY_REPORT.md
COPY_COMPUTE_OVERLAP_REPORT.md
WSL2_NATIVE_RUNTIME_DIFFERENCE.md
B09_MEMORY_RUNTIME_OPTIMIZATION.md
```

---

# 18. B10 — VAE Production Optimization

## 目标

保持原始 VAE 数值语义和图像品质，优化大画幅解码性能及显存稳定性。

首先继承孟总已有：

```text
VAE V1
VAE V2
VAE V3
Isolated Decode Recovery
Runtime VAE Mode Selection
```

必须区分：

```text
Independent VAE Process PASS
Development Runtime PASS
Released Product PASS
Production Stability PASS
```

研究：

```text
V01 V2 Production Qualification
V02 V3 Remaining Workloads
V03 Conv2D Profiling
V04 Conv3D Profiling
V05 Radiance NHWC Conv
V06 Implicit GEMM
V07 MIOpen ROCm 10.2 Tuning
V08 GroupNorm/Activation Fusion
V09 Decoder Buffer Reuse
V10 Mixed Resolution Queue
V11 Model Switching
V12 VRAM Return
```

分别测量：

```text
Cold Decode
Warm Decode
Isolated Decode
Resident Decode
Model Reload
Recovery Decode
```

采用完全相同的输入 Latent 对比。

必须进行逐像素验证。

禁止未经验证的 VAE Tiling 和边界语义变化。

如果 B01 证明 VAE 占比较低，则降低相关研发投入，优先解决稳定性和显存归还。

输出：

```text
VAE_KERNEL_COMPARISON.csv
VAE_PIXEL_EQUIVALENCE.json
B10_VAE_OPTIMIZATION.md
```

---

# 19. B11 — Scientific Quality, Numerical Correctness & Performance Attribution

这是全项目强制门禁。

必须从 B03 开始贯穿所有研发阶段。

## 19.1 冻结输入

保存：

```text
Model SHA256
Model Config SHA256
Prompt
Negative Prompt
Reference Images
Conditioning Tensor
Initial Latent
Seed
Width
Height
Scheduler
Sampler
Steps
CFG
Cache Policy
Text Encoder Configuration
VAE Configuration
```

不能仅依靠 Seed 相同保证输入一致。

应直接冻结初始 Latent 和 Conditioning Tensor。

## 19.2 六级质量验证

```text
Q0 — Baseline Determinism
Q1 — Independent Operator Correctness
Q2 — DiT Block Equivalence
Q3 — Full Denoise Trajectory
Q4 — Final Image Equivalence
Q5 — Production Quality
```

Q0：验证原始产品重复运行的确定性。

Q1：验证独立 Kernel 数值正确性。

Q2：验证实际 Block 中间张量。

Q3：验证完整 24/25/40 Steps Latent 轨迹。

Q4：验证最终 Latent 和解码图像。

Q5：验证真实产品工作负载、建筑、游戏、文生图、编辑、多参考图。

若原始产品存在非确定性，必须单独分析并建立可信参考，不能伪造逐位一致。

ROCm 10.2 迁移造成的数值变化与新优化造成的变化必须分别归因。

## 19.3 品质保持分级

| 等级 | 定义 | 裁决 |
|---|---|---|
| Q-A | 中间张量、最终 Latent、像素逐位一致 | 优先准入 |
| Q-B | 部分中间张量不同，但完整确认集最终 Latent及像素一致 | 可准入 |
| Q-C | 像素不同，但存在统计品质等效证据 | 独立科研候选，待用户授权 |
| Q-D | 品质退化、数值异常或证据不足 | 禁止默认启用 |

本次默认只允许 Q-A/Q-B 进入正式产品加速配置。

对于 Q-C：

必须提供：

```text
PSNR
SSIM
LPIPS
OCR Accuracy
Prompt Alignment
Artifact Audit
Human Blind Review
```

但上述指标不能替代严格一致性门禁。

人工盲评未经真实执行，不得标记 PASS。

## 19.4 科学评测集

建议冻结：

```text
Development Set: 64 Prompts
Confirmation Set: 128 Prompts
```

覆盖：

- 中文文字。
- 英文文字。
- 建筑设计。
- 游戏场景。
- 人物。
- 商品。
- 复杂空间关系。
- 高细节纹理。
- 长 Prompt。
- 多参考图编辑。

开发集用于研发迭代。

确认集必须冻结，不用于反复调参。

对于 1024²/2048²、两种正式步数，目标规模为：

```text
192 Prompts × 4 Product Configurations
= 768 Baseline Images
+ 768 Optimized Images
= 1536 Images
```

以上是单独协议的完整挑战矩阵。

Protocol-P 与 Protocol-R 不混合统计。

全部产品画幅、编辑和多参考场景另行建立覆盖矩阵。

允许采用分阶段准入避免重复生成，但不得将缩减后的数据集冒充完整测试。

基线图像可在环境、输入及模型完全一致时复用。

## 19.5 独立消融实验

建立：

```text
R0: Original BF16 Baseline
R1: GEMM Optimization Only
R2: Attention Optimization Only
R3: GEMM–Attention Fusion Only
R4: FFN Fusion Only
R5: Exact Graph Optimization Only
R6: Memory Optimization Only
R7: VAE Optimization Only
R8: Runtime Optimization Only
R9: Qualified Combined Optimization
```

对 R9 执行逐项关闭实验：

```text
R9-minus-GEMM
R9-minus-Attention
R9-minus-Fusion
R9-minus-Memory
R9-minus-VAE
R9-minus-Runtime
```

防止重复计算收益。

必须解释：

- 单项优化的独立贡献。
- 组合后的增量贡献。
- 技术之间的相互作用。
- 性能退化条件。
- 自动回退条件。

## 19.6 统计规范

每项正式微基准建议至少：

```text
3 Independent Processes
5 Warmup Iterations
20 Measured Iterations
```

对于高成本完整生图，根据测量方差增加合理重复次数。

使用配对 A/B 或 ABBA 等交错实验顺序。

报告：

```text
P50
P95
Mean
Standard Deviation
Minimum
Maximum
Sample Count
Confidence Interval
```

记录实际 GPU 温度、频率及功耗。

WSL2 无法获取的指标标注 UNAVAILABLE，不填写估算值冒充实测。

未达到可靠统计门槛的收益不能作为正式性能结论。

## 19.7 性能挑战目标

| 级别 | 端到端加速 | 耗时下降 |
|---|---:|---:|
| 基础 | 1.10× | 9.1% |
| 良好 | 1.20× | 16.7% |
| 优秀 | 1.30× | 23.1% |
| 重大突破 | 1.50× | 33.3% |

以上为科研挑战目标，不是预先承诺。

完成 B01 后根据 Amdahl 定律及真实模块耗时重新核定目标。

如果没有发现达到品质门禁的性能优化，也必须如实交付负面科研结论。

禁止为了达到目标降低图像品质。

---

# 20. B12 — Moduoduo Turnkey BF16 Acceleration Pack

这是本项目最重要的工程交付任务。

不能仅交付：

```text
HIP Kernel Source
科研报告
Microbenchmark
实验脚本
```

必须进一步封装为：

# QIR-BF16 Acceleration Pack v1.0

## 20.1 产品架构

```text
Moduoduo Runtime
        |
ComfyUI Worker
        |
QIR-BF16 Product Adapter
        |
Qualified Kernel Selection
        |
ROCm Libraries / HIP / Triton
        |
AMD Radeon GPU
```

原则：

- 保留现有产品 API。
- 保留现有 Workflow。
- 保留 BF16 模型。
- 保留当前最佳 F0。
- 仅替换通过品质和性能门禁的计算路径。
- 不强制替换为 Radiance Runtime。
- 不要求孟总团队重构产品。

## 20.2 必须交付的产品组件

```text
BF16 HIP Kernel Pack
Triton Kernel Pack
ComfyUI Custom Nodes
TunableOp Database
hipBLASLt Tuning Database
Attention Backend
Shape Selection Registry
Product Runtime Adapter
Qualification Manifest
Native Linux Validation Tools
```

仅包含已经真实实现的组件。

不存在合格优化的类别，可不提供默认实现，但必须记录原因。

## 20.3 自动选择机制

运行时根据以下条件选择合格实现：

```text
GPU Architecture
GPU Model
ROCm Version
PyTorch Version
Library Version
Model Version
Tensor Shape
Dtype
Stride
Layout
Mask
Workspace Budget
Quality Qualification
```

未经准入的 Shape 或软件环境必须回退原产品实现。

禁止自动尝试未经验证的实验 Kernel。

缓存调优配置必须与硬件、库版本和 Shape 绑定。

不得假设同为 gfx1100 就能够直接共享最优调优结果。

## 20.4 产品配置

实现类似以下能力，具体 Schema 根据真实产品设计：

```yaml
qir_bf16:
  enabled: true
  required_rocm: "10.2.0"
  quality_mode: pixel_exact

  gemm:
    backend: qualified_auto

  attention:
    optimized_backend: qualified_auto
    fallback: existing_f0

  fusion:
    enabled: qualified_auto
    preserve_rounding: true

  memory:
    weight_precision: bf16
    kv_cache_precision: bf16

  safety:
    require_qualification_manifest: true
    fallback_on_unsupported_shape: true
    log_selected_kernel: true
```

所有 `qualified_auto` 仅允许选择已经验证通过的实现。

如果实际产品无法访问或集成尚未完成，必须将该配置明确标记为候选接口，不能假装是已经可用的产品功能。

## 20.5 一键使用体验

必须提供并真实测试：

```bash
./install.sh
./doctor.sh
./validate.sh
./benchmark.sh
./rollback.sh
```

具体要求：

### install.sh

- 检查 ROCm 10.2。
- 检查 GPU。
- 检查 Python/PyTorch。
- 检查 ComfyUI。
- 安装真实依赖。
- 编译或安装已验证组件。
- 不破坏现有环境。
- 支持干净卸载。

### doctor.sh

- 自动识别 WSL2 或 Native Linux。
- 检查实际加载的 GPU 库。
- 检查 GPU Kernel 可用性。
- 检查模型兼容性。
- 输出合格和不合格能力。

### validate.sh

- 独立 Kernel 数值验证。
- 实际产品模块调用。
- BF16 精度检查。
- 固定输入图像一致性验证。
- 自动回退验证。

### benchmark.sh

- 测量原始产品。
- 测量优化产品。
- 自动生成 Before/After 对比。
- 输出 P50/P95。
- 输出峰值显存。
- 输出单卡理论日产能。
- 输出实际观察到的吞吐量。

### rollback.sh

- 恢复原产品路径。
- 移除或停用新增组件。
- 不影响模型权重。
- 不影响已有 Workflow。
- 不破坏原有 F0。

## 20.6 软件工程要求

必须提供：

- 清晰 API。
- 独立构建。
- 版本锁定。
- CMake 或必要编译脚本。
- Python Extension。
- 最小集成示例。
- 自动化测试。
- 错误处理。
- 安全回退。
- 性能日志。
- 兼容性说明。
- 许可证清单。

优先交付符合孟总现有技术栈的 ComfyUI Custom Node 和最小 Runtime Patch。

不为暂时不需要的框架开发大量无关 Adapter。

---

# 21. B13 — Physical Stability & Native Linux Production Qualification

## 21.1 当前 WSL2 稳定性

必须尽可能完成：

```text
Cold Start
Warm Start
Repeated Generation
Mixed Resolution Queue
Model Switching
Memory Reclamation
Cache Invalidation
Reference Editing
Unsupported Shape Fallback
Installation
Uninstallation
Rollback
```

建议核心科研规格每种至少连续生成 100 张。

开展长时间运行验证，目标覆盖孟总已有的 16 小时产品长窗，并争取 24 小时完整压力测试。

必须按实际完成数量报告。

禁止将不足 100 张的测试称为 100 张稳定性验证通过。

禁止将短时间运行推断为 24 小时 PASS。

记录：

```text
Successful Requests
Failed Requests
OOM
GPU Errors
Process Crashes
Memory Growth
Latency Drift
Fallback Count
Numerical Failures
```

## 21.2 Native Linux 自动化验证包

由于当前实验真机为 WSL2，必须提供 Native Linux 独立验收工具。

至少包含：

```bash
./native_linux_doctor.sh
./native_linux_validate.sh
./native_linux_profile.sh
./native_linux_benchmark.sh
./native_linux_stability.sh
```

验证内容：

1. ROCm 10.2 Native Linux。
2. RX 7900 XTX gfx1100。
3. 完整 BF16 GPU 执行。
4. BF16 Kernel 数值验证。
5. Attention Backend。
6. 原生 rocBLAS/hipBLASLt。
7. ROCprofiler 能力。
8. 原生 KFD Runtime。
9. SDMA Copy。
10. 真实产品显存驻留。
11. 四种核心产品规格。
12. 全部登记画幅。
13. 官方编辑。
14. 多参考图编辑。
15. 完整长时间稳定性。
16. 产品安装与回滚。

必须允许孟总团队不阅读完整科研报告，就能执行全部验收。

提供自动生成验收报告的工具。

若尚无 Native Linux GPU：

```text
NATIVE_LINUX_PRODUCTION_GATE = PENDING
```

不得将脚本准备完成视为 Native Linux 验收完成。

---

# 22. B14 — Technology Transfer & Release Closure

## 22.1 独立交付目录

在主仓库建立：

```text
deliverables/QIR-BF16-1.1/
```

建议结构：

```text
deliverables/QIR-BF16-1.1/
│
├── START_HERE_CN.md
├── MENG_EXECUTIVE_SUMMARY_CN.md
├── QUICK_START_5MIN_CN.md
├── FINAL_REPORT_CN.md
├── PERFORMANCE_BEFORE_AFTER.md
├── QUALITY_CERTIFICATION.md
├── ROCM_10_2_COMPATIBILITY.md
├── TECHNOLOGY_TRANSFER_MATRIX.md
├── PRODUCT_INTEGRATION_GUIDE_CN.md
├── NATIVE_LINUX_VALIDATION_GUIDE.md
├── LIMITATIONS.md
├── LICENSE_REVIEW.md
│
├── product/
│   ├── comfyui_custom_nodes/
│   ├── bf16_hip_kernels/
│   ├── triton_kernels/
│   ├── attention/
│   ├── tuning_database/
│   ├── runtime_adapter/
│   ├── runtime_patches/
│   ├── include/
│   └── qualification_manifest.json
│
├── release/
│   ├── install.sh
│   ├── doctor.sh
│   ├── validate.sh
│   ├── benchmark.sh
│   ├── rollback.sh
│   └── native_linux/
│
├── examples/
│   ├── minimal_integration.py
│   └── product_configuration.yaml
│
├── reports/
│   ├── B00_PHYSICAL_QUALIFICATION.md
│   ├── B01_PRODUCT_BASELINE.md
│   ├── B02_RADIANCE_BF16_CENSUS.md
│   ├── B03_GEMM_LIBRARY.md
│   ├── B04_BF16_GEMM_KERNEL.md
│   ├── B05_ATTENTION.md
│   ├── B06_IMAGE_EDITING.md
│   ├── B07_COOPERATIVE_FUSION.md
│   ├── B08_FFN_FUSION.md
│   ├── B09_MEMORY_RUNTIME.md
│   ├── B10_VAE.md
│   ├── B11_SCIENTIFIC_QUALITY.md
│   ├── B12_PRODUCT_INTEGRATION.md
│   ├── B13_STABILITY.md
│   └── B14_RELEASE_CLOSURE.md
│
├── tests/
│   ├── operator/
│   ├── numerical/
│   ├── integration/
│   ├── image_equivalence/
│   ├── performance/
│   └── stability/
│
└── evidence_index/
    ├── SHA256SUMS
    ├── experiment_registry.json
    ├── benchmark_ledger.jsonl
    ├── numerical_ledger.jsonl
    └── artifact_locations.json
```

科研过程和商品化资产必须分离。

孟总团队优先使用 `product/` 和 `release/`。

不需要阅读所有科研过程文档。

## 22.2 技术转移矩阵

每项技术必须记录：

```text
Technology
Source
BF16 Compatibility
GPU Architecture
Correctness
WSL2 Verification
Native Linux Verification
Microbenchmark Speedup
Module Speedup
End-to-End Speedup
Integration Cost
Dependencies
License
Fallback
Product Admission
```

明确区分：

```text
READY_FOR_NATIVE_VALIDATION
RESEARCH_ONLY
PRODUCT_CANDIDATE
PRODUCTION_QUALIFIED
REJECTED
```

WSL2 真机通过但未进行 Native Linux 验证的组件，不得标为 PRODUCTION_QUALIFIED。

## 22.3 许可证与上游贡献

核查：

- Radiance 源码许可。
- 所有复用 Kernel 许可。
- ROCm 库使用条件。
- ComfyUI 相关许可。
- 模型及权重商业使用授权。
- 第三方组件 NOTICE。

不得因为引擎源码允许商业使用，就推断模型权重也允许商业使用。

可通用化的优化技术，形成独立上游贡献建议或最小 PR Patch。

可能的上游包括：

```text
ROCm
hipBLASLt
rocBLAS
PyTorch
AOTriton
Triton
Radiance
ComfyUI
```

未经授权不直接向第三方仓库提交变更。

---

# 23. 给孟总的最终汇报必须回答的十五个问题

1. 当前 BF16 产品的真实计算瓶颈是什么？
2. ROCm 10.2 相比历史软件栈有什么实测收益？
3. Radiance 最新版本使用了哪些适合 BF16 的技术？
4. 哪些技术能够直接迁移？
5. 哪些技术因品质风险或性能不足被排除？
6. BF16 GEMM 最佳实现是什么？
7. 现有 F0 Attention 还能提升多少？
8. 官方编辑和多参考图编辑性能覆盖如何？
9. 算子融合分别带来多少收益？
10. 24GB 显存驻留和 VAE 稳定性是否改善？
11. 1024²、25/40 Steps 快了多少？
12. 2048²、25/40 Steps 快了多少？
13. 孟总实际 24/40 Steps 产品性能提升多少？
14. 单卡日产能及能耗改善多少？
15. 孟总工程师如何安装、集成、验收和安全回滚？

---

# 24. 必须输出的最终性能汇报表

## 表 A：当前 WSL2 真实科研性能

| 产品规格 | 原始 BF16 | 优化 BF16 | 加速比 | 品质等级 | 峰值显存 |
|---|---:|---:|---:|---|---:|
| 1024² / 25 Steps | 实测 | 实测 | 计算 | 实测 | 实测 |
| 1024² / 40 Steps | 实测 | 实测 | 计算 | 实测 | 实测 |
| 2048² / 25 Steps | 实测 | 实测 | 计算 | 实测 | 实测 |
| 2048² / 40 Steps | 实测 | 实测 | 计算 | 实测 | 实测 |

无法完成的项目必须标注真实状态。

## 表 B：孟总实际产品规格

独立报告全部实际登记的文生图和编辑画幅，以及 24/40 Steps。

## 表 C：技术收益归因

| 技术 | 单算子收益 | 模块收益 | 整图收益 | 品质 | 产品裁决 |
|---|---:|---:|---:|---|---|

## 表 D：单卡生产效率

必须同时报告：

```text
Seconds per Image
P50
P95
Images per Hour
Theoretical Images per 24 Hours
Observed Images per Hour
Observed Long-run Throughput
Peak VRAM
Energy per Image if measurable
```

理论日产能：

```text
86400 / Average Complete Request Time
```

真实产能应按实际连续运行窗口的成功图片数量计算，包含调度、失败、恢复和必要的等待时间。

理论日产能与真实连续运行产能必须分开。

## 表 E：Native Linux 正式准入

| 项目 | WSL2 实测 | Native Linux 实测 | 产品状态 |
|---|---|---|---|
| GEMM | 真实状态 | 真实状态 | 真实状态 |
| Attention | 真实状态 | 真实状态 | 真实状态 |
| Fusion | 真实状态 | 真实状态 | 真实状态 |
| VAE | 真实状态 | 真实状态 | 真实状态 |
| 完整产品 | 真实状态 | 真实状态 | 真实状态 |

禁止提前填写 PASS。

---

# 25. 研发执行顺序

## Phase 1 — 实验准入与研究基础

```text
B00 → B01 → B02
```

立即完成 ROCm 10.2 物理准入、模型基线、真实 Shape Census 和 Radiance 最新源码审阅。

B02 可与不冲突的环境准备并行推进。

## Phase 2 — 主要性能突破

```text
B03 → B04 → B05 → B06
```

优先充分利用官方 GEMM 库。

随后研究 Radiance BF16 Kernel、F0 增量优化和编辑覆盖。

## Phase 3 — 深度性能优化

```text
B07 → B08 → B09 → B10
```

优化跨算子访存、FFN、精确计算图、显存及 VAE。

依据 B01 瓶颈动态调整资源。

## Phase 4 — 科学验证

```text
B11
```

数值及性能验证从 B03 开始贯穿全程。

最终完成冻结确认集及组合消融。

## Phase 5 — 产品交付

```text
B12 → B13 → B14
```

完成独立产品加速包、WSL2 真机稳定性、Native Linux 自动化复验工具和最终技术转移。

---

# 26. 最终任务状态与发布裁决

必须分别输出：

```text
ROCM_10_2_WSL2_GATE
GPU_EXECUTION_GATE
BF16_PRECISION_GATE
GEMM_CORRECTNESS_GATE
ATTENTION_CORRECTNESS_GATE
FUSION_CORRECTNESS_GATE
IMAGE_QUALITY_GATE
PERFORMANCE_GATE
WSL2_STABILITY_GATE
PRODUCT_PACKAGING_GATE
PRODUCT_INTEGRATION_GATE
NATIVE_LINUX_GATE
LICENSE_GATE
```

最终可能状态：

### RESEARCH_PASS

当前 WSL2 真机科研验证通过，获得有价值的 BF16 性能成果。

### TRANSFER_READY

通过质量及性能门禁的组件已完成产品封装、兼容性验证及 Native Linux 自动化验收工具。

### PRODUCTION_QUALIFIED

只有实际 Native Linux 真机、真实产品集成、完整品质及稳定性验收通过后才能授予。

### PARTIAL

部分科学研究和工程交付完成，仍存在未解决问题。

### BLOCKED

存在无法克服的真实环境、硬件、权限或模型资产问题。

### NO_QUALIFIED_SPEEDUP

完成严谨科研验证，但没有发现能够同时通过品质和性能门禁的优化方案。

不得将任务执行完毕等同于所有性能挑战目标达成。

---

# 27. 任务完成后的机器清理

完成全部可执行实验后：

- 持久化全部证据。
- 校验重要文件。
- 确认 Git 工作树状态。
- 确认 GitHub PR 状态。
- 确认实验日志完整。
- 停止本次任务创建的临时进程。
- 释放本次任务占用的 GPU 显存。
- 清理明确属于本次任务的临时资源。
- 保留可复现实验环境。
- 保留必要模型缓存。
- 不删除用户原有文件。
- 不停止其他用户或产品服务。

记录任务执行前后的实际 GPU 状态。

禁止为了清理机器而删除唯一科研证据。

---

# 28. 最终行动指令

立即启动 MISSION QIR-BF16-1.1。

首先完成：

```text
B00 — ROCm 10.2 WSL2 Physical Qualification
B01 — BF16 Product Baseline & HIP Event Attribution
B02 — Latest Radiance BF16 Technology Census
```

充分复用 QIR-RADIANCE-1.1 和 QIR-KERNEL-2.0 已有成果。

以当前真实 WSL2 + RX 7900 XTX 24GB 为科研平台，以 Native Linux + ROCm 10.2 为最终商品化平台。

优先研究：

```text
01 ROCm 10.2 hipBLASLt / Origami / TunableOp
02 Radiance-inspired BF16 GEMM
03 F0 Autotune & Exact BF16 Attention
04 GEMM–Attention Cooperative Fusion
05 Rounding-preserving FFN Fusion
06 Editing Attention Coverage
07 BF16 Memory Residency
08 VAE Optimization
```

保持 BF16 精度和原始图像品质。

不以减少采样步数、降低分辨率、量化或近似计算获取性能收益。

遇到问题必须进行源码级根因分析。

能在 WSL2 上完成的研究必须尽可能完成。

不能在 WSL2 上执行的 Native Linux 专属验证，必须转化为可直接执行的验收工具，并明确记录待验证状态。

最终交付给孟总的必须是：

**可直接理解的结论、真实可审计的性能证据、独立可复用的高性能 GPU Kernel、经过验证的调优数据库、低成本产品集成组件，以及一键安装、验证、性能测试和安全回滚工具。**

不能仅交付大量科研报告。

全部工作完成后，以中文提供完整最终汇报、GitHub PR、性能数据、品质证据、产品交付位置及尚未完成的 Native Linux 准入项目。

立即执行。