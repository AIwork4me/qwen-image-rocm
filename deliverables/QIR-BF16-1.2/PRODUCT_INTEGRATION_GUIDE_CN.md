# 产品集成指南 — A7 v2（QIR-BF16-1.2-FINAL F01 修订）

## 1. 集成模式（不改模型 / 不改 API / 不重构 Runtime）

```
现有产品 attention 调用点
        ↓ 插入（1 行）
dispatch_a7_v2(q,k,v, variant, fallback=原调用)
        ↓ Guard 链逐项判定
dtype/batch/head_dim/mask语义/layout(D维连续)/triton版本/显存/注册表命中
        ↓                                ↓
命中 → A7 v2 内核（记录 config）      未命中 → 原产品路径（记录 reasons）
```

## 2. Guard 清单（dispatcher.py 实现，全部留痕）

| Guard | 规则 | 未过行为 |
|---|---|---|
| 启用开关 | `QIR_A7V2_ENABLED=1`（默认关） | 回退 |
| Shape | 注册表命中（4 工作点） | 回退 |
| Mask | 无语义 mask 的目标段 | 回退 |
| Layout | D 维（最内维）stride==1 | 回退（E0012 教训） |
| 数值等级 | manifest E2 / STRICT 逐位 | 按你选择 |
| 资源 | free VRAM ≥ 2GiB | 回退 |
| stages=4 | 永不选择（注册表否决） | — |

## 3. 目标配置 Schema（PT02 示例，以实际 manifest 为准）

```yaml
qir_bf16:
  enabled: false                     # 默认关
  attention:
    candidate: a7_v2
    variants: [strict, perf]         # strict(T4) = 与本项目 v1 内核逐位相同（相对产品参考仍为 E2）
    require_native_linux_qualification: true   # 未完成前不启用
    fallback: original_product_dispatch
    supported_architecture: [gfx1100]
    require_qualified_shape: true
    require_supported_mask: true
    require_supported_layout: true
    require_bounded_workspace: true  # 0 MiB
```

## 4. 回退分类（不能一律回退 F0）

dispatcher 输出的回退原因区分：原 F0 适用 / 原 masked attention 适用（参考段）/
原编辑路径适用 / 无安全回退（显式拒绝并抛错）。

## 5. 验收与回滚

`release/validate.sh`（组件级）→ `release/native_linux/native_linux_*`（N01–N05 阶段）→
`release/rollback.sh`（零残留）。验收记录写入 `qualification_manifest.json` 的
native_linux_qualification 字段后，方可讨论默认启用。

## 6. 许可

包内 LICENSE（MIT）+ NOTICE（Radiance 源码研究仅方法借鉴，无源码包含；
上游贡献候选另见 TECHNOLOGY_TRANSFER_MATRIX）。

---

## F01 修订补充（2026-12-12）

1. **三模式**：`QIR_A7V2_MODE` ∈ RESEARCH / NATIVE_VALIDATION / PRODUCTION（默认 RESEARCH）。
   PRODUCTION 另需 `qualification_records/` 四类记录（native_linux/numerical/image_quality/performance，
   各含自哈希）、环境身份与内核工件 sha256 与 manifest 一致；**PERF 默认不允许进入生产**。
2. **唯一配置源**：变体/cell 映射以 `a7_config.json` 为准（M2 曾将 T6 误标为 STRICT，已修正为 T4）。
3. **组件准入状态**：`RESEARCH_PASS / READY_FOR_CUSTOMER_NATIVE_VALIDATION`。
   PRODUCTION_QUALIFIED 与 CUSTOMER_IMAGE_QUALITY_PASS **未授予**（需孟总 Native Linux 完整验收）。
4. **F0 对照**：`release/native_linux/native_linux_benchmark.sh f0ab`（QIR_F0_HOOK 注入）；
   全部对照使用有界分块参考，绝不物化完整 Score 矩阵。
