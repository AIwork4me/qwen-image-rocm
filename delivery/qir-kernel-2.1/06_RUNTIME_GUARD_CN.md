# Runtime Guard 说明

- 默认关闭；`QIR21_EXACT_GEMM=off` / `QIR21_VAE_CONV2D=off`。
- 四层 Guard：平台、环境（live Validator + CSV SHA256）、算子（TN 布局、
  dtype、15 shape）、进程状态（已有 TunableOp/缓存/结果）。
- TunableOp 是进程级单例；加载后的解无法通过公开 API 清除。因此：
  - 只在干净 Worker 中激活；
  - 任何部分失败 → 关闭 TunableOp + 标记 TAINTED + 明确原因码；
  - 保证 stock 回退必须重启 Worker。
- 未知 shape 不调优、不记录，走 PyTorch `Default`（stock）。
- 绝不现场 autotune；tuning 强制关闭。
- VAE 接入 `comfy.ops.Conv3d._conv_forward`（cast_bias_weight 上下文内），
  不绕过权重 cast / patch / offload / 反量化。
- 热路径开销：dispatch 状态检查 ~0.9 µs；昂贵检查只在启动 Preflight。

## 2.2.1 Worker 生命周期

`QIR21_DEDICATED_WORKER=1` 是进程所有者显式契约，受控 launcher 自动设置；
不是安全认证。未声明所有权的 ComfyUI 节点拒绝优化激活。受控子进程在请求的
激活失败、异常或 TAINTED 时退出 78；launcher 仅管理自己启动的子进程。
状态 RESTART_REQUIRED 不是已恢复 stock；必须停止旧进程并启动新 stock Worker。
不得在运行中热切换，也不能依据数值相同推断算法命中。物理重新验收待完成。
