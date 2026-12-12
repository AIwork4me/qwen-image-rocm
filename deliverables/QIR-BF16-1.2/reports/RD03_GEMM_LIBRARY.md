# RD03 — 原生 BF16 GEMM 性能研究（QIR-BF16-1.2-M2 状态）

**日期**: 2026-12-12　**基线**: S04 首轮（E0003/E0004/E0006，本任务书继承）　**M2 增量**: 无新 GEMM 实验（排期于 AQ 线后）

## S04 既得结论（继承有效）

- G0 torch.mm（rocBLAS）：真实 Shape 94–100 TFLOPS（RLG gate_up 34.2ms/97.3、down 33.5ms/99.1）；
- G4 TunableOp：4096³ 方阵 **+12.2%**、deep-K down **+7.5%**、RLG to_q **+6.0%**；
  大矩形无收益 → **逐 Shape 裁决，禁全域开关**；
- 冷调优 20min 不足，**热启动 DB + 增量 ~3min 验证可行**；DB 已归档
  `product/tuning_database/TUNABLEOP_WSL2_2026-12-12.csv`；
- 数学参考：rel_l2 ≈ 1e-3 量级（bf16 GEMM 正常舍入位）。

## M2 未决项（如实）

- G2/G3 hipBLASLt 直调与 Heuristic/Origami：NOT_RUN（S04 遗留）；
- G5 CK / G6 Triton GEMM：NOT_RUN；
- G7 Radiance 原生：NOT_RUN（RD02 加载路径待打通）；
- F01 packed QKV 的 GEMM 收益（XF01 源码分析已定位机会，基准待跑）。

## 裁决

```
BF16_GEMM_GATE = PARTIAL（G0/G4 完成；G2/G3/G5/G6/G7 + packed-QKV 待执行）
```
