# FINAL_BEST_COMBINATION_CN — 最佳组合加速方案（QIR-BF16-1.2-FINAL）

## 结论

**最佳组合 = A7 注意力单件**（STRICT 为默认产品变体，PERF 为可选）。

实测依据（E0018，真实 block-0 权重，四工作点）：

| 组合 | 块级 vs R0 | 说明 |
|---|---|---|
| TOP1 单件（A7 STRICT） | 1.14–1.53× | 主交付 |
| TOP2 单件（A7 PERF） | 1.11–1.58× | E2 变体 |
| TOP1+Packed QKV（R6a） | ≈TOP1 单件（1.13–1.53×） | packed 零增量 |
| TOP2+Packed QKV（R6b） | ≈TOP2 单件 | 同上 |
| TOP1+HIP Graph | 未块级实测 | 子图探针 +4.8%（E0019）；静态形状约束未入产品 |

- 任务书要求的 TOP1+TOP2 / TOP1+TOP3 / TOP2+TOP3 / 三件组合中：TOP1 与 TOP2 为**同一内核的变体开关**
  （a7_config.json 单一交付，不能重复计收益）；TOP3（HIP Graph）为静态形状工程项，按证据不推荐。
- 不得将独立加速比相乘（§4.C 红线）；所有组合数字为块级实测。

## 商品化交付（F15）

```
QIR-BF16 Acceleration Pack — Research Final
└── product/attention/a7_v2/     # 内核+dispatcher+registry+守卫+测试（28/28 回归）
    release/                     # install/doctor/validate/benchmark/rollback（E0021 实测）
    release/native_linux/        # 孟总验收套件（f0ab F0 可注入对照，全有界参考）
    product/tuning_database/     # 可选：TunableOp 小形状微收益（E2 注意）
```

状态：`RESEARCH_PASS / PORTABLE_COMPONENT_VALIDATED / READY_FOR_CUSTOMER_NATIVE_VALIDATION`；
`BEST_STRICT_COMBINATION = A7 STRICT 单件`；`BEST_MATHEMATICAL_PERFORMANCE_COMBINATION = A7 PERF 单件`。
PRODUCTION_QUALIFIED / CUSTOMER_IMAGE_QUALITY_PASS **未授予**。
