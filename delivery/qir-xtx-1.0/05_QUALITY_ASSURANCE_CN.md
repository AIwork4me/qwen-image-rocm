# 品质保证

## EXACT 的定义
BF16 输出张量的**原始字节** SHA-256 相等，且 shape/dtype/元素数相同。`torch.equal` 不是充分条件（有符号零可通过）。

## 本包判定器（R01 修正后）
`src/qir_xtx/numerics.py`：

- 位级不符 → `FAIL`（fail-closed），并给出原因码与统计。
- 原因码优先级：`DTYPE_MISMATCH` → `SHAPE_MISMATCH` → `TRUNCATED_OUTPUT` / `ELEMENT_COUNT_MISMATCH` → `NONFINITE_OUTPUT` → `SIGNED_ZERO_MISMATCH` / `HASH_MISMATCH`。
- `NONFINITE_OUTPUT`：NaN/Inf 直接从原始字节统计（不信任调用方传入的 `finite` 标志）。
- `SIGNED_ZERO_MISMATCH`：只有符号零字节不同的情况单独归类，不被"看起来一样"吞掉。
- 每次自检都验证：可重复性（两次执行字节相同）、有限性、原始字节哈希、元素数、shape、dtype。
- 结果字段固定包含 `numerical_pass_implies_dispatch_pass: false` 与 `dispatch_pass: "NOT_VERIFIED"`。
- 派发层（`src/qir_xtx/dispatch.py`）独立判定；声称优化但观测到 Stock → `STOCK_FALLBACK_MASQUERADE`。

## 变异测试
`src/qir_xtx/mutation.py` 对每个变异重新执行真实判定，结果见
`HEALTH_CHECK_MUTATION_RESULTS.json`（8/8 检出）：

| # | 变异 | 期望判定 | 实际 |
|---|---|---|---|
| 1 | NaN（bf16 0x7FC0） | FAIL / `NONFINITE_OUTPUT` | 同 |
| 2 | +Inf（bf16 0x7F80） | FAIL / `NONFINITE_OUTPUT` | 同 |
| 3 | 有符号零（+0.0 → −0.0） | FAIL / `SIGNED_ZERO_MISMATCH` | 同 |
| 4 | 数值不同（1 bf16 ulp） | FAIL / `HASH_MISMATCH` | 同 |
| 5 | 输出截断（少一个元素） | FAIL / `TRUNCATED_OUTPUT` | 同 |
| 6 | dtype 错误（bf16 → fp16） | FAIL / `DTYPE_MISMATCH` | 同 |
| 7 | shape 错误（4×4 → 2×8） | FAIL / `SHAPE_MISMATCH` | 同 |
| 8 | Stock 回退伪装成优化命中 | FAIL / `STOCK_FALLBACK_MASQUERADE` | 同 |

`tests/test_numerics.py::test_shipped_mutation_results_match_a_live_run` 会重跑该套件并与
随包 JSON 比对，防止证据与代码漂移。

> 说明：战役期间另有一套位级判定器（位于本交付子树之外，报告过 9/9 变异测试）。本文件只对本包内的
> `numerics.py` / `dispatch.py` 及其 8 项变异证据负责，不复用、不冒充那套结果。

## 本轮品质事实
| 项目 | 结果 |
|---|---|
| VAE conv1 Conv3d vs Conv2d | 位级一致（CPU/GPU 同 SHA） |
| NN 布局 vs Stock | 0/18 位级一致 |
| Fused QKV Q/K/V | Q 部分一致，K/V 不一致 |
| Attention einsum vs SDPA math | 不一致（max 4.9e-4） |
| 全模型重复同配置 | PNG 字节一致 |
| 全模型改驻留策略 | 58.8% 像素不同 |

## 本机数值自检（真实执行）
Windows 开发机：bf16 512×512 matmul，两次执行 → `PASS`（可重复、有限、字节哈希一致、元素数 262144）。
该结果只说明**一个 Stock 算子**的数值自检通过，不构成派发、性能或产品结论。证据：
`evidence/R01_HEALTH_CHECK.json`。

## 未建立
- 24/40 步逐 tensor 轨迹哈希（ComfyUI 未暴露）
- VAE 整段 RGBA/Alpha 位级
- 真实 F0 输出
- 任何 Linux GPU 物理验收

**结论：整模型 EXACT = `NOT_ESTABLISHED`；产品准入 = `PRODUCT_ADMISSION_NOT_ESTABLISHED`。**
