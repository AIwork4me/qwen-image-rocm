# 运行时护栏（四层 + 默认 OFF）

## 层级
1. **包完整性**：`ARTIFACT_MANIFEST.json` 逐文件 SHA-256；缺失/不匹配 → 拒绝。
2. **运行时**：torch/HIP/ROCm 主版本；架构必须含 gfx1100；显存 ≥23 GiB。
3. **Solution 表**：空表/缺表 → 拒绝激活；未知 Shape → 回退 Stock。
4. **实际派发**：启用前必须提供派发回执；当前无合格 solution，故不启用。

## 状态机
`OFF → ENABLED → OFF`，`TAINTED` 保留给回执缺失/异常检测。
状态写入 `$QIR_XTX_STATE_DIR/state.json`，临时文件 + 原子替换；历史记录不可变追加。

## 明确不做
- 不改模型权重
- 不写外部 TunableOp 缓存
- 不现场 Autotune
- 不静默降级后报告成功
- 不删除用户文件

## 健康检查（分层）
package_integrity / runtime_detected / gpu_identity / compatibility / solution_table /
numerical_selftest / gemm_dispatch / conv_dispatch / attention_backend / worker /
memory_profile / product_qualified —— 每层独立状态，未测即 `NOT_ESTABLISHED`。

当前实测：`product_qualified = NOT_ESTABLISHED`。
