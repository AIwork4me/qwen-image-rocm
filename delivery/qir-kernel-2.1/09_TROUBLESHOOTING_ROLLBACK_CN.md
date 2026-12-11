# 故障排查与回退

| 现象 | 原因码 | 处理 |
|---|---|---|
| GEMM 未启用 | `FLAG_OFF` | 设置 `QIR21_EXACT_GEMM=on` |
| GEMM 被拒绝 | `PREFLIGHT_REJECTED` | 查看 `preflight.blocked_codes`；常见为 Validator/VRAM/缓存冲突 |
| 进程已有 TunableOp | `OK_PRISTINE_ENABLE_STATE` 失败 | 专用 Worker 重启；不要共享进程 |
| 存在 `tunableop_results*.csv` | `OK_NO_CACHE_CONFLICT` 失败 | 移除/备份用户缓存后重启；Guard 不会覆盖它 |
| 加载失败 | `CSV_REJECTED_BY_TUNABLEOP` | 校验 CSV SHA256/Validator；进程已 TAINTED |
| 自检失败 | `SELFTEST_BITWISE_FAILED` | 保持 stock，记录日志，停止启用 |
| VAE 未启用 | `FLAG_OFF` / `UNQUALIFIED_DEVICE...` | 检查 `QIR21_VAE_CONV2D=on` 与设备 |
| ComfyUI 已有原生路径 | `NATIVE_UPSTREAM_PATH_PRESENT` | 使用上游原生路径，不重复 Patch |
| 回退后想再启用 | `PROCESS_TAINTED` | 重启 Worker |
| 2.0 旧节点冲突 | `LEGACY_QIR20_NODE_DETECTED` | 按 `LEGACY_VERSION_MIGRATION_GUIDE_CN.md` 移除/改名；不要直接共存 |
| 包 Hash 不匹配 | `package_integrity` | 重新解包交付包；不要改受管文件后继续使用 |
| 健康检查 rc=0 | 仅当前模式通过 | 不要把它当成产品资格；`product_qualified` 始终 false |

回退步骤：`scripts/rollback.sh /path/to/ComfyUI` → 重启 Worker → 用
`health_check.py --mode off` 确认 stock 可见性，或在**新 Worker** 中用
`--mode preflight` 确认状态。TunableOp 结果无法公开清除，因此**不要**在同一
进程里反复启用/回退。Health Check 的 `runtime/physical` 通过不代表 F0/XTX/
16h/OCR/Human Review 通过。

2.2.1 回退只解除本版拥有的链接；请先停止自己启动的 Worker，并使用与安装
相同的 QIR21_INSTALL_DIR。不会自动终止外部 PID 或删除包目录。
`ACTIVATION_ACCEPTED` 只代表启动激活回执，不是 HTTP/model readiness 或 GEMM
命中。缺真实命中 trace 时 physical 不通过；运行态不可用需重新启动新 stock。
