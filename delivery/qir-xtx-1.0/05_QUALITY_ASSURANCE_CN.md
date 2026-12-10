# 品质保证

## EXACT 的定义
BF16 输出张量的**原始字节** SHA-256 相等，且 shape/dtype 相同。`torch.equal` 不是充分条件（有符号零可通过）。

## 判定器
`src/qir_xtx` 与 `bench/qir_xtx/common/numerical.py`：
- 位级不符 → 抛异常（fail-closed），并附带完整统计。
- NaN/Inf → 拒绝。
- 形状/类型/声明不符 → 拒绝。
- 变异测试 9/9 通过，含：错误形状、错误 dtype、NaN、Inf、有符号零字节翻转、单字节翻转、非张量。

## 本轮品质事实
| 项目 | 结果 |
|---|---|
| VAE conv1 Conv3d vs Conv2d | 位级一致（CPU/GPU 同 SHA） |
| NN 布局 vs Stock | 0/18 位级一致 |
| Fused QKV Q/K/V | Q 部分一致，K/V 不一致 |
| Attention einsum vs SDPA math | 不一致（max 4.9e-4） |
| 全模型重复同配置 | PNG 字节一致 |
| 全模型改驻留策略 | 58.8% 像素不同 |

## 未建立
- 24/40 步逐 tensor 轨迹哈希（ComfyUI 未暴露）
- VAE 整段 RGBA/Alpha 位级
- 真实 F0 输出

**结论：整模型 EXACT = `NOT_ESTABLISHED`。**
