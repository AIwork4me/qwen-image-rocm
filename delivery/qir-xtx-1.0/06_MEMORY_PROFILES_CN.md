# 显存 Profile

> R01 修正：**物理容量不等于显存 Profile**。此前 `guard.py` 用 `vram_gib >= 23` 直接判
> `memory_profile = PASS`，本轮删除该逻辑。

## 归因方法
Windows 性能计数器，按进程：
- `\GPU Process Memory(pid_*)\Dedicated Usage`
- `\GPU Process Memory(pid_*)\Shared Usage`

不使用 `torch.cuda.mem_get_info` 作为物理占用依据（实测在 13 GB 驻留时仍报 ~25.6 GB free）。

## 五项分离（`src/qir_xtx/memory.py`）
| 组件 | 含义 | 本机状态 |
|---|---|---|
| `hardware_capacity` | 设备物理容量（23.98 GiB） | 已记录，仅容量 |
| `runtime_budget` | 运行时/分配器预算（如 22 GiB 目标） | 未记录 |
| `model_memory_qualification` | 全模型显存测量 + 方法 + 证据文件 | 未记录 |
| `sampled_peak` | 采样器观测峰值 | 未记录 |
| `workload_result` | 真实负载是否完成（分辨率/步数/耗时） | 未记录 |

判定：
- 没有模型运行证据 → `MEMORY_PROFILE_NOT_ESTABLISHED`（本机结果）。
- 只有五项齐全、模型资格成立、峰值 ≤ 运行时预算、共享溢出为 0、负载完成 → `MEMORY_PROFILE_PASS`。
- 峰值超预算 / 有共享溢出 / 负载未完成 → `MEMORY_PROFILE_FAIL`。
- `capacity_alone_is_not_a_profile: true` 始终写入结果。

## 实测
| 配置 | 峰值专用 | 共享溢出 |
|---|---:|---:|
| 1024²/24 | 22.42 GiB | 2.88–4.73 GiB |
| 2048²/24 | 22.42 GiB | 4.69 GiB |
| 2048²/40 | 22.46 GiB | 4.37 GiB |

峰值与分辨率几乎无关 → 由加载期主导；阶段归因 `NOT_ESTABLISHED`。

## Profiles
| 名称 | 定义 | 状态 |
|---|---|---|
| FASTEST_EXACT | Stock | 唯一可用（无加速） |
| BALANCED-24G | Stock | `OFF / NOT_ADMITTED` |
| LOW-MEMORY | Stock | `OFF / NOT_ADMITTED` |
| 22G_RESEARCH | — | **未达成** |

## 结论
24 GB 可运行 2048²/40，但不满足"无系统内存迁移"；22 GiB 目标未达成。
显存 Profile 结论：`MEMORY_PROFILE_NOT_ESTABLISHED`。
