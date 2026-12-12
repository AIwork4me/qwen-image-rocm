# S06 — Exact BF16 Attention（首轮：oracle + 后端矩阵 + A7 v1，QIR-BF16-1.2）

**日期**: 2026-12-12　**实验**: E0005（oracle/探针）+ **E0007（A7 Triton FA v1 首验，rc=0）**　**数据级**: D1/D2-Shape

## A7 Triton FA v1 首验结果（E0007，受监督 research-8g）

**内核**：`research/attention_lab/triton_fa.py` —— 分块在线 softmax、fp32 统计（m_i/l_i）、bf16 QK/PV tl.dot（f32 累加）、无 Score 物化、非因果、D=128 constexpr。

### 正确性（vs 分块精确 fp32 oracle）

| Shape | rel_l2 | max_abs | NaN | 评级 |
|---|---:|---:|---:|---|
| 512×756 | 2.21e-3 | 1.28e-3 | 0 | 与 SDPA math bf16（1.66e-3）同量级 = BF16 P 舍入正常位置 |
| **BDU1024cens 4096×4340** | **2.27e-3** | 5.46e-4 | 0 | 真实工作点通过 |

### 性能（HIP Event n=20，最佳配置 BM128/BN64/nw8）

| 工作点 | Q×KV | v1 p50 | std | 历史F0(NativeLinux) | v1/F0 |
|---|---|---:|---:|---:|---:|
| BDU1024 | 4096×4340 | **6.08ms** | 0.14 | 4.164ms | 0.69× |
| UPL1920 | 8160×9001 | **24.51ms** | 1.55 | 17.278ms | 0.70× |
| RLG2752 | 16512×18428 | **110.39ms** | 1.77 | 84.661ms | 0.77× |

**注意**：F0 为孟总 Native Linux 历史数据（不同平台/栈），比值仅作量级参考，非公平 A/B（任务书 §5.3 红线）。WSL2 同机 A/B 留待 A1/A2 后端可得后执行。

### Tile 配置消融（RLG2752）

| BM×BN×warps | p50 | 相对 |
|---|---:|---:|
| **128×64×8** | **110.39ms** | 1.00×（最优） |
| 128×128×8 | 162.74ms | 1.47× |
| 64×128×4 | 315.59ms | 2.86× |

→ RDNA3 上 BN64 显著优于 BN128（LDS/寄存器压力特性），warps=8 关键。

### v1 → v2 优化方向（已排期）

1. K 布局预转置（k^T 连续存储，消除 strided load）
2. num_stages 提升（GPREV 式双缓冲，A04 迁移）
3. Q 分块 L2 swizzle（head-pair 调度）
4. 与 oracle 的逐行抽样验证扩展到 UPL/RLG（当前 BDU 全量）

## A 侧后端能力矩阵（当前环境实测/核查）

| 组 | 后端 | 状态 | 说明 |
|---|---|---|---|
| A0 | 产品等价（census 所用 SDPA math 分解：bmm+softmax+bmm） | **真实工作点 REJECT_UNSAFE_FALLBACK**（见下表）；小 Shape 可用 | 1.1 census 抓到 bmm/baddbmm/softmax 证明产品等价配方即此路径 |
| A1 | F0 / Autotune ON | **NOT_RUN（缺 F0 源码与 AITER/Triton FA wheels）** | 资产不可访问记录在案 |
| A2 | ROCm 10.2 兼容 FlashAttention | **BLOCKED（wheel 缺失）** | venv 无 flash_attn；SDPA FLASH 后端 hipErrorInvalidImage（aotriton.images 打包缺失，B00 确认同 Windows 根因） |
| A3 | AOTriton | BLOCKED（同上） | |
| A4 | CK attention | NOT_RUN（待评估 10.2 wheel 可得性） | |
| A5/A6 | Radiance native / prefix-self | NOT_RUN（需 libr3d 10.2 重建） | S02 普查完成，入口明确 |
| A7 | Radiance-inspired Triton FA（自研） | **本轮核心研究物** | 环境唯一可合法跑真实工作点的路线 |

## 物化门禁量化（E0005 real_workpoint_gate）

| 工作点 | Q×KV | 物化 Score(fp32) | math 后端裁决 |
|---|---|---:|---|
| BDU1024cens | 4096×4110 | 2,055 MiB | REJECT（>512MiB 门禁） |
| UPL1920 | 8160×9001 | 8,965 MiB | REJECT |
| BDAportrait | 12288×12537 | 18,805 MiB | REJECT |
| RLG2752 | 16512×18428 | **37,143 MiB** | REJECT（超总显存） |

→ **无 flash 类分块后端时，本机连一个真实工作点都不可合法执行**。这是 A7（自研 Triton FA）的战略依据。

## 分块精确 oracle（attn_reference.py，已验证）

| 验证 | 结果 |
|---|---|
| 块尺寸稳定性（kv_chunk 1024 vs 256，Q=512/KV=2048） | rel_l2=6.7e-7（fp32 求和次序量级）✓ |
| SDPA MATH bf16 vs oracle | rel_l2=1.66e-3 —— **与 BF16 GEMM 舍入噪声同量级**（数值位置一致） |
| 极端输入 ±50 | rel_l2=2.6e-4，max_abs=0.008，零 NaN（softmax 在线最大值稳定）✓ |
| RLG2752 有界运行（kv_chunk=256） | 1.6s，峰值 +3.36GiB，零 NaN ✓ —— **大工作点正确性 oracle 就绪** |

oracle 语义：fp32 统计（在线 max/sum）、fp32 PV 累加、bf16 输入——即任务书认可的"数学等价但浮点归约顺序不同"参考。

## 裁决与下一步

```
ATTENTION_CORRECTNESS_GATE = PARTIAL→改善（A7 v1 vs oracle 通过小 Shape + BDU 真实工作点；
  UPL/RLG 逐行验证待扩）
A7 v1 = 本机首个可合法执行全部真实工作点的 attention 后端（历史 math 路径 2.0–37.1GiB 物化全 REJECT）
A7 v2 优化 + A5/A6（libr3d 10.2 重建）对照 = 下阶段
```
