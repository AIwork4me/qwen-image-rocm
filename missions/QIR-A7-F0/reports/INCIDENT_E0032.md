# 事故记录 — 块级批次 GPU 故障链与根因隔离（2026-12-12 18:52–19:0x）

> 本报告覆盖 E0032/E0028r/E0030 三次故障、E0036/E0037 两次鉴别实验、根因结论与修复。

## 时间线

| 时刻 | 事件 |
|---|---|
| 18:49:30 | E0028 首跑：`modnorm` 广播 bug → RuntimeError（rc=1，纯软件错误，无 GPU 异常） |
| 18:49-18:51 | E0029/E0030/E0031 同 bug 快速失败（各 ~3s）；熔断器对 rc≠0 的 GPU_ERROR 分类跳闸×4 |
| ~18:50:15 | `modnorm` 修复落盘（掩码广播形式，eps=1e-6 保持产品语义） |
| 18:51:43 | E0032 启动（**恰好加载到修复版脚本**），权重加载成功后执行块前向 |
| 18:52:2x | **GPU stall 30000ms → HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION → SIGABRT（rc=134）** |
| 18:52:31 | 监督器 EXP_FAIL + BREAKER_TRIP（stop_queue_on:GPU_ERROR）|
| 18:53 | 主机侧核查：Windows 事件零新增（无 WHEA/driver）；显存即时完全恢复 24260/24536 MiB |
| 18:54:0x | 凭证据解除熔断（authorization 全文入账本），E0036 诊断排首位 |
| 18:54:37-43 | **E0036 诊断 PASS（DIAG_ALL_OK，5.8s）**：同一代码/形状/缓存逐步复跑 r0→strict→perf 全链 + 各 3 次计时，零异常 |
| 18:55+ | 块级批次 E0028-E0032 重启（有界重试第 2 次） |

## 定性（终版，经 E0037 鉴别后修订）

**初始定性 TRANSIENT_DEVICE_FAULT 被后续证据推翻**：E0028r/E0030 复跑同样崩溃
（合计 3 次，同签名、同阶段）→ 非瞬态。E0037 鉴别实验（block_forward r0×5 +
strict×5，每次调用后同步）10/10 全过 → 故障触发条件隔离为：

**根因：无同步链式 kernel 提交（async pipeline 深度竞争）**
- 崩溃路径：qaf_block.py 数值段 3 次 block_forward 背靠背无同步 + bench() warmup=10
  无同步链式提交 → GPU queue 停滞（FaultMonitor 30s）→ HSA aperture violation → SIGABRT；
- 通过路径：warmup=2（E0036，链深 2 低于阈值）、每次调用后同步（E0037，链深 1）；
- 性质：**本机 WSL2/ROCm 栈的软件-驱动交互缺陷**（host 级全程健康：三次故障零
  Windows 硬件事件、显存即时完全恢复），与三连挂死亡域（固件级）不同类。

## 修复

1. `bench()` warmup 逐调用同步（计时协议不变：event 对 + 逐迭代同步）；
2. `qaf_block.py` 数值段逐后端同步；
3. `run_qaf.sh` preflight 失败中止 bug 修复（原管道退出码丢失，熔断跳闸后仍会
   违规执行——E0030 即因此越闸运行；该 bug 继承自 FINAL 的 run_exp.sh，一并修正在案）。

## 处置纪律对照

- GPU 异常后先恢复健康检查 ✓（事件日志 + free_vram + 熔断器状态）
- 凭证据授权解除 ✓（authorization 五点理由入账本）
- 诊断先行 ✓（E0036 最小复现探针，而非直接重跑批次）
- 有界重试 ✓（块级批次至多第 2 次尝试；若再现同类故障则停止块级实验并降级结论）
- 失败记录零删除 ✓（E0028-E0032 首轮 4×软件错误 + 1×瞬态全部留档）
