# RD04 — Radiance 式 BF16 WMMA 内核深研（QIR-BF16-1.2-M2 状态）

**日期**: 2026-12-12　**M2 增量**: A7 系列实证了 WMMA 基元层的行为特性（供 K01–K20 消融设计复用）

## M2 新证据（来自 AQ 线，直接可用）

1. **`v_wmma_f32_16x16x16_bf16`（w32）确认为 Triton→gfx1100 的 dot 下降目标**
   （AQ05 ISA 实证，与 Radiance libr3d 同一硬件基元）；
2. **流水/资源协同定量**（AQ04/AQ05）：同一 WMMA 基元下，软件流水 −32%、
   免掩码 −18%、寄存器饱和（VGPR 256）与 LDS 64KB 上限决定 stages=3 甜点——
   **验证了任务书"数据搬运与计算重叠可能比矩阵指令更重要"的假设**；
3. K08（双缓冲）/K12（VGPR 压力）/K13（occupancy）在 attention 域的定量样本已获得；
   GEMM 域的 K01–K20 系统消融待 G7 加载路径打通后开展。

## 裁决

```
RD04 = ATTENTION_DOMAIN_EVIDENCE_COMPLETE / GEMM_DOMAIN_PENDING
```
