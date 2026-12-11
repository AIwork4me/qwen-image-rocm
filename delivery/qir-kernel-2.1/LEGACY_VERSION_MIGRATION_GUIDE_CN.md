# QIR-KERNEL-2.0 → 2.1 迁移指南（安全优先）

## 为什么不能直接共存

- QIR2.0 自定义节点 `qir20_exact_gemm` 在 import 时按 `QIR20_EXACT_GEMM=auto`
  的默认值可能自动启用 TunableOp；QIR2.1 的安全前提是**默认 OFF + 专用 Worker +
  pristine TunableOp 状态**。
- 两个节点同时存在会造成重复 import、重复 Activation、Solution Table 互相污染、
  VAE 重复 Patch、回退行为不明确。
- 因此 QIR2.1 安装脚本检测到 `qir20_exact_gemm` 时默认拒绝（exit 6），不会自动
  删除用户节点。

## 推荐迁移步骤

1. 停止原 Worker，记录启动参数。
2. 将旧节点目录或符号链接移到 custom_nodes **之外**；不得仅在扫描目录内改名。
3. unset QIR20_EXACT_GEMM，保持旧包和用户配置不变。
4. 使用新的 QIR21_INSTALL_DIR 安装，不覆盖不同版本；发现旧 qir21_dispatch 链接时，
   先由操作者核实原链接并将其移出扫描目录。
5. 按 Quickstart 进行 package 检查；实际 GPU 重新验收通过后使用受控 Worker。
6. 回退前停止本版 Worker；使用同一 QIR21_INSTALL_DIR 执行 rollback.sh，只移除本版
   拥有的链接，必要时操作者恢复旧链接，再启动全新 Worker。

不允许自动共存、自动覆盖、递归 purge 或按外部 PID 文件停止进程。
历史版本保留仅供追溯。
