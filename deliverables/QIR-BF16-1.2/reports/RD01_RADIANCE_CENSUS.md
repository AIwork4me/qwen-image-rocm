# RD01 — Radiance 最新源码与 BF16 能力闭合（QIR-BF16-1.2-M2）

**日期**: 2026-12-12　**基线**: S02 普查（radiance 2.9.0）

## 1. 版本复核（本轮实测）

- Codeberg `StillDeadcode/radiance` 当前最新 **2.9.0**（2026-12-10，commit acd9098689）；
  49 个 tag 中无更新版本 → **S02 普查基线仍然有效**。
- 本地源码树 `~/qir/src/radiance-2.9.0` 与上游最新一致，继续作为研究基线。

## 2. S02 普查的 M2 增量确认

S02 已交付 `RADIANCE_BF16_TECHNOLOGY_CENSUS.md`（SOURCE_VERIFIED 级，80 行）+
`BF16_TECHNOLOGY_TRANSFER_MATRIX.csv`。M2 本轮新增交叉验证：

| S02 普查结论 | M2 新证据 | 状态 |
|---|---|---|
| `v_wmma_f32_16x16x16_bf16`（w32，f32 累加）是 gfx1100 BF16 矩阵主路径 | **A7 因子化内核 ISA 实证**：同指令 384 条/内核（E1M1s3），与 Radiance 同基元 | SOURCE_VERIFIED + GPU_VERIFIED（自家内核） |
| LDS pitch+1 无冲突 staging | A7 的 s3 配置 LDS=64KB 恰好打满 hw 上限（AQ05）——Radiance 的 staging 设计同理受 64KB 约束 | SOURCE_VERIFIED |
| 软件流水（GPREV 寄存器预取） | **A7 的 P 因子 −32% 复现了同一机制的价值**；Radiance 手写调度 vs Triton 自动流水 | TRANSFER_READY（技术同族） |
| Online softmax fp32 统计 | A7 v1/v2 同语义，oracle 验证 2.2e-3 | GPU_VERIFIED |
| attn_prefix_self（prefill h256 家族） | 尚未真机调用（RD02 待办） | SOURCE_VERIFIED / NOT_RUN |

## 3. 七个关键问题的当前回答

1. **Radiance 是否有真正原生 BF16 GEMM？** 是——libr3d arm 家族七类（m16/m64/tiled
   ALU/tiled WMMA/logits/MoE），全部 f32 累加（F16ACC 臂除外，已排除）。
2. **哪些 BF16 kernel 实际支持 gfx1100？** libr3d 全部（libr4d=RDNA4 专属不适用）。
3. **Attention 是否保留 BF16/FP32 数值语义？** 源码级是（qk=bf16 精确路径、WMMA f32
   累加、p16 重缩放）；真机统计量精度验证 = RD05。
4. **哪些优化来自 IQ8R 特有结构？** BTS/K6/I8/I4R KV cache、had_quant 融合、fp8
   staging（S02 §6 T4 清单）。
5. **哪些可独立迁移到 BF16？** S02 §6 T2/T3 清单：宏 tile+wave 切分、B-fragment 复用、
   LDS pitch+1、寄存器软件流水、GPREV/KLATE、BTS、fence 精简、单次收窄。
6. **哪些值得孟总产品实现？** A7 v2 已实证其一（软件流水家族）；GEMM 侧待 RD03/G7
   实测裁决。
7. **哪些不适用/已被覆盖？** 量化全家、hc 门控、MLA/GDN（结构不匹配）。

## 4. 状态标签（技术分级）

见 `BF16_TECHNOLOGY_TRANSFER_MATRIX.csv`（S02 交付，M2 维护）——本轮把
"BF16 软件流水"行升级为 `PERFORMANCE_VERIFIED`（A7 P 因子证据）。

## 5. 裁决

```
RADIANCE_SOURCE_CENSUS_GATE = PASS（2.9.0 仍最新；S02 普查有效；M2 交叉验证增补）
```
