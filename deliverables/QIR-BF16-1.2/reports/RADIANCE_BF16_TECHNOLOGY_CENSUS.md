# S02.2/S02.3 — Radiance BF16 技术普查（QIR-BF16-1.2）

**源码版本**: radiance 2.9.0（上游最新，见版本审计）　**日期**: 2026-12-12
**性质**: SOURCE_VERIFIED 源码级普查；除标注外全部 Physical Verification Status = NOT_RUN（S04–S09 真机验证）

---

## 1. 关键架构事实

1. **gfx1100 上的唯一设备库是 `libr3d`**（libhalo 的 RDNA3 移植版）+ `libgeneric`（硬件中立后备）。`libr4d`（RDNA4 专用）不适用本机。
2. **qwenimage21 插件一分为三**：bf16 / block-fp8 / IQ8R 容器共用一套图。**bf16 容器全程 bf16**（`w_bf16` 路径：所有 Linear 走 bf16 GEMM arm 家族，QK 保持 `qk=bf16` 精确计算，KV bf16）。IQ8R 容器的 QK 走 i8——本任务数值红线直接排除。
3. **产品模型结构（源码确认，与 B01.1 一致）**：`h += tanh(g1)·attn(LN(h)(1+s1)); h += tanh(g2)·mlp(LN(h)(1+s2))`（tanh 门控残差）；ZeroCenterRMSNorm（有效增益 1+w，f32 `wadd`）；packed QKV `{T, 3·qd}`；Q/K per-head norm 权重；RoPE axes_dims_rope 三段；FFN gate_up + down（SwiGLU）；共享 modulation 4 行 + timestep MLP + norm_out。
4. **rad-kbench**：官方内核基准/正确性工具（libref oracle、red-zone 内存安全检查、hipEvent 计时）。本机构建产物未含该二进制；源码与 fixtures（`data/kernels*.rkb`）在，可按需重建。

## 2. BF16 GEMM arm 家族（libr3d，全部 NT 布局：y[M,N]=a[M,K]@w[N,K]^T）

| Arm | 源文件 | M 段 | 设计要点（源码确认） | 累加 |
|---|---|---|---|---|
| m16 WMMA | `r3d_gemm_dt16_nt_m16_wmma.hip` | M≤16 | 16 行 tile/wave，LDS staging，slab 结构 | **f32**，存储单次收窄 |
| m16 ALU | `r3d_gemm_dt16_nt_m16.hip` | M≤16 | `r3d_gemm_nt_bf16_m16` fdot2 ALU 孪生 | f32 |
| m64 WMMA | `r3d_gemm_bf16_nt_m64_wmma.hip` | 17–127 | MT 个 16 行 tile/块；**B-fragment 跨 MT 行 tile 复用**（权重流每 16 列 tile 只读一次）；Split-K f32 partial + reduce kernel；**寄存器软件流水**（本步 WMMA 期间预取下一步 fragment）；F16ACC 低精度臂被显式文档化为损失模式 | **f32 主臂**（F16ACC 臂 = 低精度，排除） |
| tiled ALU | `r3d_vocab_bf16.hip:731` | 大 M（prefill 高度） | 128×128 tile，ALU v_fdot2，64 f32 acc/lane（8×8 方阵） | f32 |
| **tiled WMMA** | `r3d_vocab_bf16_wmma.hip:128` | **大 M 主力** | **128×128 宏 tile；8 wave 按列切分（wave 拥有 16 列 × 128 行 = 8 个 16×16 WMMA tile，无重复工作）；K 以 32 深度块推进（2 次 WMMA 步）；LDS bf16 staging，pitch+1 dword 无 bank 冲突**；矩阵核 512 FLOPS/clk/CU vs ALU ~256 | **f32**（`v_wmma_f32_16x16x16_bf16_w32`），存储单次收窄 |
| logits | `r3dh_logits_gemm_bf16.hip` | LM 头 | 专用 | f32 输出 |
| MoE | `r3d_moe_gemm_bf16.hip` | MoE 路由 | 专用 | — |

**真实 Shape 映射预估**（M=8160/16512 大 M Linear）：走 tiled WMMA arm。**S04 首个实测对象**。

## 3. WMMA 基元层（kernelcommon/rad_gpu_wmma_gfx11.h）

- `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`：**BF16 输入 / F32 累加 / wave32**——数值语义与 rocBLAS bf16 GEMM 同级，满足任务书 BF16 红线（原始 FP32 累加）。
- f16 孪生 `wmma_f32_16x16x16_f16_w32`；注释指明 libr4d 偏好 f16 打包做 softmax 路径（RDNA4 行为，gfx1100 上按 libr3d bf16 路径为准）。

## 4. Attention（libr3d，prefill 1206 行 / decode 1991 行 / paged 1652 行）

`attn_prefix_self` op（qwenimage21 声明：q_dtype=bf16, kv_dtype=bf16, qk=bf16 精确路径）：

| 技术 | 源码证据 | 裁决要点 |
|---|---|---|
| Prefix-self 分块 exact attention | `r3d_attn_prefill_h256.hip`（HEAD_DIM 256 家族；注释确认 h256 为该家族主路径） | 分块有界（无完整 Score 物化）；**S06 实测对象** |
| 在线 softmax 重缩放 | 源码含 per-tile 重缩放结构（p16/v4s 重缩放路径） | 精确性取决于统计量精度——**S06 数值门禁必须验证**（f16 统计臂存在即触发 E2 降级） |
| PV 用 WMMA f32 累加 | `acc[g+j] = D::wmma(vb[j], p16, acc[g+j])`（line 817） | f32 累加 ✓ |
| **BTS**：块表 SGPR 暂存 | 每 tile 一次 SGPR 载入，省 2 次串行内存往返 | 迁移价值高（K6/I8 路径专属优化，bf16 路径部分适用） |
| **GPREV**：V 预取 | tile ti+1 的 V 在 ti 的 96 次 WMMA 期间预取进寄存器 | 独立于量化，可迁移 |
| **KLATE**：K 延迟取 | K fragment 死亡点后才取下一 m-tile 的 K，控制寄存器压力 | 可迁移 |
| fence 精简化 | 默认 fence 每 tile 两次全向量 cache 失效 → 只保留 LDS 需要的次序 | 可迁移 |
| fp8/i8 KV cache 路径 | O_QK8/O_PV8/K6/I8/I4R 选项臂 | **量化专属，本任务排除**（红线） |
| Paged KV（h128） | `r3d_attn_paged_h128.hip`（HEAD_DIM 128 页式） | qwenimage21 hd=128 → **S06 确认实际命中哪个文件/臂**（h256 vs h128 家族选择逻辑待核） |

## 5. 融合与算子（qwenimage21.cpp + libr3d）

| 算子 | 源码 | BF16 适用裁决 |
|---|---|---|
| ZeroCenterRMSNorm（1+w 增益，f32 wadd） | `dit_rmsnorm(...wadd)` | **T2 高价值**：孟总产品同结构（Qwen-RMSNorm 变体）；f32 归一化语义保留 |
| QKV packed GEMM | `b_qkv {T, 3·qd}` 单缓冲 | **T2**：F01 对应；产品已 packed？S03 Registry 核实 |
| QK Norm（per-head RMS） | `dit.blk.%d.q_norm/k_norm.weight` | 结构确认；融合候选 F04 |
| RoPE（axes 三段） | `dit_rope(...)` | 融合候选 F04/F05 |
| 门控残差 tanh(g)·subln | 块结构源码 | **T2**：Rounding-preserving 融合研究（S08） |
| SwiGLU FFN | gate_up + down | S08 对象 |
| 调制链（4 行 D-wide + silu） | `dit_dense/dit_mod` | 小 M GEMM（m16/m64 arm 相关） |
| `ln_mod_had_quant_i8g` / `gated_had_quant` | Hadamard+量化融合 | **量化专属，排除**；但其"norm+mod 融合"外壳思想可借鉴 |
| hc_bf16（hyper-connections） | `r3dh_hc_bf16.hip` | Qwen4-Exp 专属结构，本产品不适用（T4） |
| VAE（Wan 2.2 残差式，bf16） | vae encoder/decoder 源码 | S10 对象；NHWC/implicit GEMM 待查（`libr3d` conv 路径 S10 再查） |

## 6. 非量化依赖的横向技术（§S02.2 清单裁决摘要）

- **可迁移（T2/T3，独立于量化）**：128×128 宏 tile + 8-wave 列切分；B-fragment 复用；LDS pitch+1 无冲突 staging；寄存器软件流水（load-WMMA 重叠）；Split-K f32 partial；GPREV/KLATE 预取调度；BTS SGPR 块表；fence 精简；单次收窄存储；f32 累加 WMMA 基元；rad-kbench 的 red-zone 内存安全验证方法论。
- **量化专属（T4，本任务排除）**：IQ8R/W8A8/W4A16/W2A8/FP8/MXFP4 全家族 GEMM；had_quant 激活量化融合；I4R/K6/I8 KV cache；fp8 tile staging。
- **结构不匹配（T4）**：hc 门控残差（Qwen4-Exp）；MLA（DeepSeek）；GDN（Nemotron H 混合）。

## 7. 后续真机验证入口（写入 S04/S06 计划）

1. **S04**: 以 ROCm 10.2 工具链重建 `libr3d`（研究构建，不动 7.2 存量服务器），rad-kbench + 自建 harness 对真实 Shape 测 tiled WMMA arm vs rocBLAS/hipBLASLt/TunableOp/CK/Triton。
2. **S05**: 以 `r3d_vocab_bf16_wmma.hip`（302 行同类结构，读得完）为参考实现做自研 Kernel 消融。
3. **S06**: `attn_prefix_self` bf16 路径 vs F0（Triton FA），验证 softmax 统计量精度分级。

## 证据文件

- 源码树：WSL `~/qir/src/radiance-2.9.0`（2.9.0 = 上游最新）
- 结构 grep 输出：`work/bf16_12/s02_census.sh` 产物（本报告表格全部可溯源至该输出与文件行号）
