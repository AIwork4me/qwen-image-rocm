# XF03 — S09 代表性 DiT Block 重放（QIR-BF16-1.2-M2 状态）

**日期**: 2026-12-12　**状态**: REPLAY_FRAMEWORK_READY / R0-R6 组合实验未启动

## 框架就绪度

- S03 workload replay harness（bench_common + V2 Registry）✅；
- 单算子级全部候选已测（GEMM G0/G4、attention A7 v1/v2/因子格）✅；
- Block 级重放需要：单 Block 权重切片加载器（~0.5GB/Block × 32）+ mod/pe 采样 —— 
  **显存有界内完全可行（research-8g）**，未及执行（AQ 线优先）。

## 设计（冻结待执行）

R0 原始逐步 / R1 Qualified GEMM / R2 Qualified Attention（A7 v2 PERF 与 STRICT 双臂）/
R3 QKV packed / R4 FFN 调优 / R5 布局优化 / R6 全组合 + 逐项关闭。
Block 抽样：0/7/15/23/31；覆盖早/中/晚 denoise step 的 mod 采样。

## 裁决

```
DIT_BLOCK_REPLAY_GATE = NOT_RUN（框架与算子候选就绪）
```
