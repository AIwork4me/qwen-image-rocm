# XF02 — S08 FFN/AdaLN/保舍入融合（QIR-BF16-1.2-M2 状态）

**日期**: 2026-12-12　**M2 增量**: 产品源码审阅（XF01 同源）确认上游融合现状

## 产品现状（ComfyUI 0.43.0 qwen_image21）

| 候选 | 现状 | 裁决 |
|---|---|---|
| GEMM+Bias / GEMM+Activation | gate_up 单 GEMM + `linear_input_act("swiglu")` 折叠 | 上游已做 |
| AdaLN + Scale/Shift | `ck.adaln`（LayerNorm×(1+s) 融合，prefix/t 双段） | 上游已做 |
| RMSNorm + Scale | 同上路径 | 上游已做 |
| Gate + Residual | `addcmul_` 原位 | 上游已做 |
| 局部 torch.compile（历史 E5） | — | 待产品语义冻结后评估（现有 ck.* 融合已覆盖主干） |

## 剩余真实机会

1. **FFN 三 GEMM 的逐 Shape 调优**（gate_up 8160×24576×4096 类大 M = S04 TunableOp
   已证收益空间）；
2. Rounding-preserving 验证：上游 `linear_input_act` 的 swiglu 折叠点是否保持
   "GEMM→BF16 round→act→BF16 round"次序 —— 需 D3 张量对照（数值红线任务，
   Native Linux 采集后执行）；
3. 完整 FFN subgraph 端到端基准（gate_up+act+out 三步联合计时）—— XF01 GPU 阶段同批。

## 裁决

```
FFN_FUSION_GATE = SOURCE_ANALYSIS_COMPLETE / GPU_VALIDATION_PENDING
```
