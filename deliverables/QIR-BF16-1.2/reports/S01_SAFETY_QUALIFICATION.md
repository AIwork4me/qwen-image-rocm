# S01 — Memory Safety Supervisor 安全准入裁决（QIR-BF16-1.2）

**日期**: 2026-12-12　**状态**: 全部门禁通过，S00 GPU 健康测试及后续 GPU 实验获准

## 交付物

| 文件 | 作用 |
|---|---|
| `research/memory_supervisor/SAFETY_POLICY.yaml` | 安全策略 v2（任务书 §8.1 全量 + S00.1 三连挂教训新增 load/profiling 段） |
| `research/memory_supervisor/memory_supervisor.py` | 监督器：8 项预检门禁、原子 JSONL 账本（ext4+NTFS 双写）、熔断、单 Worker flock 锁、心跳、VRAM 恢复等待 |
| `research/memory_supervisor/gpu_worker.py` | 隔离 GPU Worker：环境配方强制注入、5s 心跳、超时 SIGTERM→宽限→人工升级（绝不 SIGKILL）、错误分类（OOM/GPU_ERROR/DEVICE_LOST/DRIVER_TIMEOUT 自动熔断）、stdout/stderr 尾部留档 |
| `research/memory_supervisor/host_observer.ps1` | Windows 宿主机侧独立观察者（1Hz GPU 利用率+commit；WSL 死亡时它存活；日志间隙=挂死窗口证据） |
| `tests/safety/test_fault_injection.py` | S01.5 CPU-only 故障注入（22 项断言） |
| 账本 | `~/qir/bf16_12/ledger/`（ext4 主）+ `evidence_index/memory_ledger.jsonl`（NTFS 镜像） |

## 八项强制门禁（§8.6）

```
MEMORY_PREFLIGHT_GATE        PASS  阶段增量预算 + 设备余量(≥6GiB) + headroom(≥1.5GiB) 三重最严
WORKSPACE_BOUND_GATE         PASS  workspace 显式申报 ≤512MiB；未知上界一律拒绝
HOST_MEMORY_GATE             PASS  宿主可用 + Windows commit（可观察时）
SINGLE_WORKER_GATE           PASS  flock 独占锁
UNSAFE_ATTENTION_FALLBACK_GATE PASS  backend 必须申报；物化 Score Matrix >512MiB 即 REJECT_UNSAFE_FALLBACK
HEARTBEAT_GATE               PASS  5s 心跳 / 60s 陈旧判定
CIRCUIT_BREAKER_GATE         PASS  OOM/GPU_ERROR/DEVICE_LOST/DRIVER_TIMEOUT/心跳丢失 五类即熔断；复位需 --authorize
EVIDENCE_PERSISTENCE_GATE    PASS  账本双写 + fsync 原子追加
```

## S01.5 故障注入（22 断言全 PASS，2026-12-12 11:36）

覆盖任务书 §8.5 全表：超阶段/超绝对预算拒、Workspace 超限拒、未知上界拒、设备显存不足停调度、宿主内存不足停调度、Attention 未申报/物化/未知上界三类拒、停止类失败熔断、陈旧心跳拒、GPU 错误禁后续、异常退出证据保全、重启后不自动重试（需人工授权复位）。附加：大驻留(≥8GiB)+VAE 组合禁令、正常实验不误杀。

## 与 1.1 「独立 harness 永久废弃」结论的调和（重要）

1.1 的废弃令针对**全模型驻留归因 harness**（13.6–16GB + 采样后 VAE 边界 = 三连挂死亡域）。
1.2 任务书明确要求的独立 Kernel 微基准在**完全不同的风险域**运行：

- 永不加载完整模型；单实验驻留 ≤12GiB（初期 2GiB），冒烟 256MiB；
- `min_device_free_after_allocation = 6GiB` → 永不贴边（对比：三连挂时峰值空闲 591MiB）；
- `ban_vae_decode_with_large_residency` → 永不复现死亡边界组合；
- 满载时长预算（单实验 ≤10min、当日 ≤40min）+ 串行 + 冷却 + 1Hz 遥测。

裁决：**显存有界微基准路线获准**；任何进入死亡域参数空间的实验（含全模型、全模型 VAE 链、贴边驻留）继续绝对禁止。

## 预算账本当前状态

- 阶段：smoke（256MiB 增量）已消耗并清退（E0001/E0002 均完成，VRAM 恢复确认）
- 下一阶段：research-2g（S04 GEMM 起步）
- 熔断器：未触发（0 次真实 GPU 错误）

## 局限（如实声明）

- 监控轮询不是绝对防死机机制（任务书红线）；观察者降低盲区但不消除硬件边际故障风险（S00.1 主因在硬件）。
- Windows commit 检查经 powershell.exe 桥接，不可用时降级不阻断（HOST 门仍有 /proc/meminfo 底线）。
- 本机 WSL 无 /dev/kfd，rocm-smi 不可用；功率/温度以宿主侧 GPU 利用率计数器近似，精度有限。
