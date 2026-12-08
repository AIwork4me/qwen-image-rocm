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

回退步骤：`scripts/rollback.sh /path/to/ComfyUI` → 重启 Worker → 用
`health_check.py` 确认 stock dispatch。TunableOp 结果无法公开清除，因此**不要**
在同一进程里反复启用/回退。
