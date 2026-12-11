# K05 — Memory Qualification & RSS Root Cause

日期：2026-12-12。

## 1. 显存（VRAM）口径（全部实测）

| 项 | 值 | 来源 |
|---|---|---|
| 物理专用显存 | 24,536 MiB | rocminfo |
| 引擎常驻（权重+arena+queue） | 22.25–22.49 GiB | 引擎启动日志 |
| 推理峰值（24,536 − 1Hz 采样最低剩余） | **24,222–24,265 MiB ≈ 23.66 GiB** | K01/K10 账本 |
| 分辨率/步数影响 | 无（常驻结构决定） | K01 四配置一致 |
| OOM | 唯一一次为 DXG 释放延迟（W11 记录），非容量 | — |
| 瓶颈 | 24 GB 可跑全部四配置（余 270–430 MiB，偏紧） | — |

## 2. Host RSS 根因（本报告核心结论）

**结论：13 MiB/请求的早期增长是分配器 arena/缓存预热，不是无界泄漏。证据：**

| 测量 | 样本 | 结果 |
|---|---|---|
| K01 短程斜率（每配置 warm+2hot） | 6 段 | **13.1–13.5 MiB/req（1024²）**、5.5–8.2（2048²）— 早期曲线 |
| K10 长程（单一服务器，连续 91 请求后终点快照） | 91 req | VmRSS **1,942,576 kB = 1.853 GiB**；起点（K01 冷启动基线）≈1.79 GiB → **总增量仅 ~60 MiB（均值 0.7 MiB/req，显著减速）** |
| smaps 结构（终点） | — | Anonymous 1,770.5 MiB（Private_Dirty 1,774.1，Private_Clean 116.8，Shared 6.1）— 增长几乎全部为匿名私有页（allocator arena 特征，无 file mapping 增长） |
| fds / Threads | 91 req | 944→947（+3，稳定）/ 36（不变） |
| VmSwap | — | 0（全程无换出） |
| 映射结构 | — | 最大映射为 265 段纯匿名（预留 arena）+ 16.5 GiB 模型文件映射（只读，常驻 VRAM 后不占 RSS 增量） |

**判别逻辑**：若是真每请求泄漏（如 kernarg/signal/tensor 未释放），91 请求应线性增长 +1.2 GiB → RSS ≈ 3.0 GiB；实测 1.85 GiB 且斜率衰减 → **有界缓存行为**。W11 观察到的 8 请求内 1.94→2.03 GiB 属同一段早期曲线。

## 3. 修正与遗留

- K10 的 forensics 采样器存在解析缺陷（int("123 kB") 的 ValueError 被 except 吞掉 → status/smaps 字段全空；仅 fds/vram_free 有效）——终点快照由独立脚本补采（`k05_endpoint.py`），中间轨迹点缺失，标注 PARTIAL_TRAJECTORY。
- 显存统计口径修正（K00 §3.3）：峰值 = 24,536 − 采样剩余（1 Hz 下界）；引擎自报常驻单列。

## 4. 对产品的建议

1. 长驻服务无需逐请求重启回收 RSS（91 请求仅 +60 MiB，曲线收敛）。
2. VRAM 余量 270–430 MiB 偏紧：同卡避免并发其他 GPU 负载；2048² 已验证可行。
3. 引擎切换等待 DXG 释放（>23,000 MiB 再启动），防误导性 OOM（W11 事故复现路径）。

证据：`~/qir/k20/evidence/K10/forensics.jsonl`（部分字段）、`k05_endpoint.py` 输出（本报告表 2）、K01 账本 rss_peak_kb 序列。
