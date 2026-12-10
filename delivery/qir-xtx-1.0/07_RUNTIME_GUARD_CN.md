# 运行时护栏（默认 OFF + 显式身份 + 状态机）

## 层级
1. **包完整性**：`ARTIFACT_MANIFEST.json`（schema v2）逐文件 SHA-256、文件计数、证据目录；空表/缺哈希/绝对路径/`..`/符号链接或重解析点逃逸/计数不符/证据不符 → 拒绝。
2. **运行时**：Python / torch / HIP 版本只作为事实记录。
3. **GPU 身份**：架构必须含 `gfx1100`；显存容量仅作硬件下限（≠ 显存 Profile）。
4. **SDK 身份**：独立记录 `rocm_sdk_version`、`hip_runtime_version`、`torch_build`、`rocblas_version`、`hipblaslt_version`、`miopen_version`、`loaded_library_hashes`、`platform_identity`。
   - `rocm_sdk_version` 只来自 SDK 元数据（`.info/version`、发行版元数据）；
   - HIP 是独立字段，**不参与** SDK 目标比较；
   - SDK 10.2 + HIP 7.x 合法；HIP 匹配不能自动批准 SDK；
   - 任一字段不可建立 → `SDK_IDENTITY_NOT_ESTABLISHED` → profile 保持禁用。
5. **Solution 表**：键是完整 GEMM 签名的 sha256；空表/缺键/未准入 → 拒绝；未知签名 → 回退 Stock。
6. **实际派发**：必须提供观测到的派发回执；声称优化但观测到 Stock → `STOCK_FALLBACK_MASQUERADE`。

## 状态机
`OFF → CANDIDATE → CONFIG_VALIDATED → ACTIVE → ACTUAL_DISPATCH_VERIFIED`，另有 `RESTART_REQUIRED`、`TAINTED`。
- 本构建无运行时实现：`ACTIVE` 与 `ACTUAL_DISPATCH_VERIFIED` **不可达**；尝试 `ACTIVE` 抛 `ACTIVATION_NOT_IMPLEMENTED`。
- 旧版 `ENABLED` 状态无法证明任何事，加载为 `TAINTED`，只能回退。
- `TAINTED` 迁移必须带原因。
- 状态写入 `$QIR_XTX_STATE_DIR/state.json`，临时文件 + 原子替换；历史不可变追加。

完整契约见 `RUNTIME_STATE_CONTRACT.md`；`claims` 在每次加载时按状态重算，手改 `state.json` 里的 `optimization_live` 无效。

## 明确不做
- 不改模型权重
- 不写外部 TunableOp 缓存
- 不现场 Autotune
- 不静默降级后报告成功
- 不把数值 PASS 说成派发 PASS
- 不把显存容量说成显存 Profile
- 不删除用户文件

## 健康检查（分层）
`package_integrity / runtime_detected / gpu_identity / sdk_identity / compatibility / solution_table / numerical_selftest / gemm_dispatch / conv_dispatch / attention_backend / worker / memory_profile / product_qualified` —— 每层独立状态，未测即 `NOT_ESTABLISHED`/`NOT_IMPLEMENTED`，绝不以单一 `rc=0` 代表全部合格。

当前实测（Windows 开发机，GPU 可见）：
- `numerical_selftest = PASS`（bf16 512×512，可重复、有限、字节哈希一致、元素数一致）
- `sdk_identity = SDK_IDENTITY_NOT_ESTABLISHED`（hipBLASLt / MIOpen 未暴露版本）
- `gemm_dispatch = NOT_VERIFIED`（无派发回执）
- `memory_profile = MEMORY_PROFILE_NOT_ESTABLISHED`（无模型运行证据）
- `product_qualified = NOT_ESTABLISHED`
