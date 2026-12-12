# S06 — Exact BF16 Attention（首轮：oracle + 后端能力矩阵，QIR-BF16-1.2）

**日期**: 2026-12-12　**实验**: E0005（受监督，research-8g 阶段）　**数据级**: D1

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
ATTENTION_CORRECTNESS_GATE = PARTIAL（oracle 与小 Shape PASS；真实后端对照 NOT_RUN）
A7 计划：Triton FA（flash 风格 tile + fp32 统计 + bf16 QK/PV dot）
  里程碑 1：BDU1024cens 上的正确性（vs oracle）+ 有界性
  里程碑 2：RLG2752 全工作点（vs oracle 抽样行验证）
  里程碑 3：性能对照（A0 小 Shape 外推无效，产品 F0 待 Native Linux）
```
