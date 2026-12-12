# AQ07 — Shape 覆盖、尾块与图像编辑准入（QIR-BF16-1.2-M2）

**日期**: 2026-12-12　**证据**: E0009（4 工作点含 BDAportrait 首测）+ E0012（尾块/前缀/布局专项）

## 1. 四个真实工作点全部覆盖（E0009/E0010）

| 工作点 | Q×KV | KV%64（天然尾） | v1 p50 | v2 PERF p50 | v2 STRICT p50 | 历史 F0（跨平台） |
|---|---|---:|---:|---:|---:|---:|
| BDU1024 | 4096×4340 | 52 | 6.29ms | 5.15ms | 4.79ms | 4.164ms |
| UPL1920 | 8160×9001 | 61 | 28.15ms | 17.73ms | 18.64ms | 17.278ms |
| BDAportrait | 12288×12537 | 57 | 54.38ms | 38.82ms | 42.13ms | 36.202ms |
| RLG2752 | 16512×18428 | 60 | 121.02ms | 72.74ms | 81.51ms | 84.661ms |

（v1/v2 PERF = E0010 三进程配对；STRICT = E0009 T4 同批对照。）

## 2. 尾块专项（E0012）

- KV%64 ∈ {0, 1, 63}：v1 / v2-PERF / T6 全部 rel_l2 2.22e-3 零 NaN；
- 前缀变体 KV−Q ∈ {14, 216, 244, 841}：2.23e-3 零 NaN；
- 历史 KV=4100 专项（E0008）：2.27e-3 零 NaN；
- 四个工作点 KV 天然非整倍数（52/61/57/60）——**每次正式运行都在测尾块路径**。

## 3. 布局覆盖（E0012）

- 存储 offset / 窄视图：✓（2.19e-3）；
- D 维非连续：**缺陷发现**（v2 需 stride_d==1，guard+回退已落地，详见 AQ06 §4）；
- 产品实际布局 (B,N,H,D)→(B,H,N,D)：stride_d=1，兼容 ✓。

## 4. 编辑场景矩阵（源码级，AQ02/XF01 交叉证据）

孟总产品（ComfyUI qwen_image21 + QwenImage21Cache，源码审阅）的 attention 语义分型：

| 场景 | 路径 | mask 语义 | A7 v2 适用性 |
|---|---|---|---|
| 文生图目标段 | `prefix_cached_attention`：目标 Q 对 [缓存前缀 + 目标] 全注意力 | **无语义 mask** | ✅ 适用（dispatcher 注册 Shape 命中即走 A7） |
| 单/多参考编辑-参考段 | `block_causal_attention`：段间 block-causal mask | 语义 causal mask | ❌ 回退原路径（dispatcher 明确拒绝） |
| Prefix Fill/Hit | 缓存层（QwenImage21Cache，孟总私有实现） | 无 mask 变化 | ✅（KV 拼接后仍全注意力；**hit 路径需 D3 张量确认 KV 布局**） |
| Masked text prefix | 产品走文本段分支 | 文本 mask | ❌ 回退 |

**边界已写入 dispatcher 与 tuning_registry.unsupported_configs**：非因果无语义 mask 的
目标图注意力是唯一启用域；其余场景（含 causal、语义 mask、全掩码行、KV=0）一律
`original_product_dispatch` 回退，无安全回退时显式拒绝。

## 5. 分辨率扩展测试状态

任务书 7 档分辨率中 4 档已有真实 Q/KV（上表）；其余（1536×1152、2048×1536、2048×2048）
**尚未从产品工作流捕获真实 Shape**——按任务书红线"不得由图像分辨率推定 Q/KV"，未
注册的 Shape 由 dispatcher 回退，不猜测启用。**待孟总侧 capture 工具采样后补入注册表**
（工具已交付 `research/tensor_capture/`，Native Linux 采集流程见 NATIVE_LINUX 指南）。

## 6. 裁决

```
AQ07_SHAPE_COVERAGE_GATE = PARTIAL_PASS
- 四真实工作点 + 尾块/前缀/布局专项 = COMPLETE
- 编辑场景语义矩阵 = SOURCE_VERIFIED（产品源码级），目标段适用性确认
- 缺口：3 档分辨率真实 Shape 待 D3 采集（工具已交付，需孟总侧执行）
```
