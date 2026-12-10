# 显存 Profile

## 归因方法
Windows 性能计数器，按进程：
- `\GPU Process Memory(pid_*)\Dedicated Usage`
- `\GPU Process Memory(pid_*)\Shared Usage`

不使用 `torch.cuda.mem_get_info` 作为物理占用依据（实测在 13 GB 驻留时仍报 ~25.6 GB free）。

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
| FASTEST_EXACT | Stock | 唯一合格 |
| BALANCED-24G | Stock | 候选禁用 |
| LOW-MEMORY | Stock | 候选禁用 |
| 22G_RESEARCH | — | **未达成** |

## 结论
24 GB 可运行 2048²/40，但不满足"无系统内存迁移"；22 GiB 目标未达成。
