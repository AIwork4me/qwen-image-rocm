# 原生 Linux 验证指南（Native Linux Validation Guide）

> WSL2 数据 ≠ 原生 Linux 产品性能（K00 §4）。本指南列出孟总团队在原生 Linux + RX 7900 XTX 上必须复验的全部项与判定标准。

## 1. 环境

- Ubuntu 24.04 LTS（裸机或 Proxmits/ESXi 直通），amdgpu DKMS + ROCm ≥ 7.2（rocm-core、hipcc、rocminfo）
- 核心差异：原生有 `/dev/kfd`、KFD sysfs、SDMA copy lane、driver event waits、rocprof — 1.1 补丁在这些存在时自动走原始路径（无需改代码）
- BIOS 建议：Resizable BAR = Enabled + Above 4G Decoding = Enabled（kernarg 直写 VRAM）

## 2. 必测矩阵（按优先级）

| # | 测试 | 命令要点 | 通过标准 |
|---|---|---|---|
| V1 | 引擎启动走 KFD 路径 | 日志确认 "AQL backend" 无 WSL2 降级行 | 启动日志无 "no /dev/kfd" 字样 |
| V2 | 四组 25/40 正式基线 | 复现指南 §1 | 记录 cold/warm/hot p50；与 WSL2 数（23.8/38.1/137.5/219.2s）对比，预期更快（SDMA+event waits） |
| V3 | W8A8 kernel 数值 | 复现指南 §2 | 0 mismatches PASS（与环境无关） |
| V4 | 确定性 | 同 seed 三进程 | PNG SHA256 逐位一致 |
| V5 | 长稳 100 张 | k10 脚本 | 成功率 100%，RSS 斜率记录 |
| V6 | ComfyUI A/B | 复现指南 §3 | 得到同机原生加速比（替换本报告 WSL2 口径） |
| V7 | 逐 kernel GPU 计时 | rocprof sys / rocm-profiler | 补齐 K03 的 UNAVAILABLE 列 |

## 3. 判定与回退

- V2 若慢于 WSL2（异常）：检查 GPU 电源模式（`rocm-smi --setpoweroverdrive`）、PCIe 链路宽度、numa。
- V3 若失败：立即停（硬件/intrinsic 差异），回报 gfx 型号与 clang 版本。
- 任何 OOM：记录 `rocm-smi --showmeminfo vram` 快照；不要降参数。

## 4. 预期复验成本

单卡一夜可完成 V1–V5（约 4–5 GPU 小时）；V6 另加约 2 小时。
