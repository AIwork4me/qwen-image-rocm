# RD05 — Radiance 原生 Attention 与 Prefix-self（QIR-BF16-1.2-M2 状态）

**日期**: 2026-12-12　**状态**: SOURCE_VERIFIED / NOT_RUN（同机 A/B 待 RD02 加载路径）

## S02 源码结论（继承）

- `attn_prefix_self`（qwenimage21 bf16 容器声明 q/kv=bf16、qk=bf16 精确路径）：
  prefill h256 家族（`r3d_attn_prefill_h256.hip`）+ paged h128 家族；
  PV 走 WMMA f32 累加（源码 line 817）；在线 softmax per-tile 重缩放；
- 1.1 补丁后 gfx1100 的 r3d_rows 注册行已补（此前 fallthrough libavx）；
- 可迁移技术清单（BTS/GPREV/KLATE/fence 精简）：见 S02 普查 §4。

## M2 增量

- A7 v2 的三因子消融为"Radiance 手写调度 vs 编译器自动流水"提供了对照点：
  A7 P 因子（Triton 自动 num_stages=3）= GPREV 家族价值在编译器侧的复现（−32%）；
- A7 v3 候选方向（若做）：BTS 式 SGPR 块表 + A7 现有三因子 —— 冻结 v2 基线、
  独立分支、先数值后性能（任务书 RD05 纪律）。

## 裁决

```
RADIANCE_NATIVE_ATTENTION_GATE = NOT_RUN（无同机数据；源码级技术提取已完成）
```
