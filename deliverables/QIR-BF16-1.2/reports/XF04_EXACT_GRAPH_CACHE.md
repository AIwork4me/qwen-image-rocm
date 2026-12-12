# XF04 — 精确前缀缓存与图依赖（QIR-BF16-1.2-M2 状态）

**日期**: 2026-12-12　**M2 增量**: 产品源码级缓存审计（XF01 同源审阅）

## 产品现有缓存（ComfyUI qwen_image21，源码确认）

- `QwenImage21Cache`（孟总 worker 私有实现，公开源码中 `prefix_cache_key(x, context,
  refs, slots)` + `prefix_cached_attention(prefix_k, prefix_v)` 定义了缓存边界）：
  目标段 Q 对 [前缀 KV 缓存 + 目标] 全注意力——**前缀 KV 在步间精确复用**
  （t=0 行、参考段、文本段对 t 不敏感的数学依赖成立）；
- `prefix_cached_attention` 内无 mask → 与 A7 v2 适用域一致（AQ07 语义矩阵）。

## 精确性裁决（任务书标准）

| 缓存对象 | 输入一致性证明 | 裁决 |
|---|---|---|
| 前缀 KV（t=0 调制行） | 源码：prefix 行固定用 t=0 的 scale/gate（_split_rows p[-1:]） | EXACT（源码级） |
| 目标段每步重算 | mod 随 t 变化 | 正确不缓存 |
| A7 v2 介入影响 | A7 只替换 attention 数学核，不改缓存边界 | 兼容（数值 E2 待 D3 行为确认） |

产品侧重复计算残留的定量审计（哪些可以进一步缓存）需要孟总私有 worker 源码 →
RESEARCH_ONLY。**近似缓存：未使用、未提议（红线）**。

```
EXACT_CACHE_GATE = SOURCE_VERIFIED（产品现有缓存数学依赖成立；无新增缓存建议）
```
