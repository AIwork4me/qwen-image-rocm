# AQ08 — 资源感知 Shape 专用调优注册表（QIR-BF16-1.2-M2）

**日期**: 2026-12-12　**交付**: `product/attention/a7_v2/tuning_registry.json`　**资源证据**: E0011 tile 扫描（18 配置，STATIC_RESOURCE_ESTIMATE）

## 1. 注册表设计（约束优先）

- 候选集**有限且封闭**：BM ∈ {64,128,256} × BN ∈ {32,64,128} × warps ∈ {4,8} ×
  stages ∈ {2,3}——全部经过编译期资源预检（无未受控 Autotune）；
- 每条记录含：GPU/架构/ROCm/Triton/内核 commit、Q/KV/头数/dim/dtype/mask 类型、
  选中配置、资源需求、实测延迟、数值等级、准入状态、回退规则；
- **静态否决规则**（AQ05 证据固化）：
  - LDS > 64KB → 编译即拒（256×128×4 等配置 COMPILE_RESOURCE_REJECTION）；
  - spill > 300 → 预判劣化（BM256 513、BM128/BN64/w4 623、stages=4 全系 469–647），
    永不选择；
  - stages=4/5 → 注册表层面排除（PERFORMANCE_CLIFF / 编译拒绝）。

## 2. 当前注册条目（4 真实工作点）

见 `tuning_registry.json`。要点：
- 四工作点统一选中 **128×64×8w**，PERF stages=3 / STRICT stages=3（T4）；
- 实测延迟：PERF = E0010 三进程配对 p50；STRICT = E0009 T4 同批；
- 数值等级 E2（PERF）/ 逐位-v1（STRICT）；
- `qualification = QUALIFIED_WSL2`，**Native Linux 复验前不升级**。

## 3. 缓存复用验证

- AQ03 已实测：独立 TRITON_CACHE_DIR 新进程冷编译 A=2.3s / B=5.2s，缓存命中后 ~0s
  ——调优产物（Triton 编译缓存 + 注册表）跨进程复用成立；
- WSL2 调优数据库 ≠ Native Linux 最优（注册表 env 字段显式标注）——
  `native_linux_benchmark.sh kernel` 重测后按 Native Linux 数据覆盖。

## 4. 裁决

```
AQ08_TUNING_REGISTRY_GATE = PASS
- 封闭候选集 + 资源预检否决规则 + 4 工作点注册 + 跨进程复用验证
- 未受控 Autotune：未使用（红线遵守）
- AQ05 tile 资源矩阵（KERNEL_RESOURCE_MATRIX.csv）作为否决规则的数据底座
```
