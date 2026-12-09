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

1. 停止产品 Worker；记录原启动命令和环境变量。
2. 在 ComfyUI `custom_nodes/` 中找到 `qir20_exact_gemm`（目录或符号链接）。
3. 不要直接删除；先改名备份，例如：
   ```bash
   mv custom_nodes/qir20_exact_gemm custom_nodes/qir20_exact_gemm.DISABLED
   ```
   如果是符号链接，删除链接本身，不要删除链接目标。
4. 确认环境变量 `QIR20_EXACT_GEMM` 未设置或为 `off`。
5. 安装 QIR2.1：
   ```bash
   QIR21_PYTHON=/path/to/comfyui/python scripts/install.sh /path/to/ComfyUI
   ```
6. 用 `--mode package`、`--mode preflight`、`--mode runtime` 分级验证；默认不启用
   优化。
7. 需要回退时：`scripts/rollback.sh /path/to/ComfyUI`，再把
   `qir20_exact_gemm.DISABLED` 改回原名（由用户决定），重启 Worker。

## 仅限受控研究的共存

设置 `QIR21_ALLOW_LEGACY_COEXIST=1` 只是绕过安装阻拦，不等于安全验证。必须在
专用机器、专用 Worker 上逐项确认：
- 2.0 节点没有自动启用；
- 2.1 preflight 的 TunableOp 状态为 pristine；
- 两者不同时写同一个结果缓存；
- 回退路径明确。
不得在客户生产 Worker 上使用共存模式。

## 安装/回退资产边界

- 安装包只管理 `QIR21_INSTALL_DIR` 与 `custom_nodes/qir21_dispatch` 链接；
- 升级时旧受管文件备份到 `QIR21_INSTALL_DIR/.qir21_backup.*`；
- 不删除用户模型、配置、其它节点、TunableOp 缓存；
- `QIR21_PURGE=1` 才会删除包目录，且仍需用户显式设置。
