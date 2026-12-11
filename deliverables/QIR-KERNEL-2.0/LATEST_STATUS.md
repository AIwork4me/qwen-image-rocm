# LATEST_STATUS — QIR-KERNEL-2.0 Overnight Closure

更新时间：2026-12-11 21:20 +08:00

## 阶段状态

| Gate | 状态 | 说明 |
|---|---|---|
| K00 基线冻结 | **进行中** | 数据已采集（binary/lib/model SHA、环境），报告已写入；补 manifest |
| K01 Radiance 25/40 正式基线 | **Phase A 运行中** | 1024²/25 ✓（cold 23.74s）、1024²/40 ✓（cold 37.71s）、2048²/25 ✓（cold 137.32s）、2048²/40 运行中；Phase B 扩样待启动 |
| K02 ComfyUI 基线 | **环境迁移中** | 权重本地已有（Windows 72GB，含验证 SHA）；ComfyUI 0.43.0 源码复制→WSL；torch 2.14.1+rocm7.2 安装中 |
| K03 DiT 归因 | 待启动 | RADIANCE_AQL_TRACE 钩子已确认（host_ns,queue,kernel,obj,gx,gy,gz,wgx,wgy,wgz） |
| K04–K10 | 排队 | — |

## 关键决定记录

1. 20-steps 全部历史数据标记 HISTORICAL_DIAGNOSTIC_ONLY（K00 §3.1）。
2. 显存口径统一 MiB/GiB 二进制，Peak = 24,536 − 采样最低剩余（1 Hz，下界）。
3. p50 = 偶数样本线性插值（先冻结后测试，K00 §3.6）。
4. ComfyUI 对照采用双路径：C0 = bf16 全精度（标准）、C1 = int8_convrot（与 IQ8R 同量化级，实用路径）；本地权重 sha256 与 X01 digest cache 对账。
5. GitHub 网络不可用 → 复用 X01 本地 ComfyUI 源码（0.43.0, b5a4321）。

## 运行中的后台任务（WSL）

- k01_phaseA2：K01 Phase A（最后一个配置 2048²/40）
- migrate：ComfyUI 源码+权重迁移 & venv & torch
- 实验账本：`~/qir/k20/evidence/K01/performance_raw.jsonl`
- 状态机：`~/qir/k20/state/k01_<size>_<steps>.txt`
