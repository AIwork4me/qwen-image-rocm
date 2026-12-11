# LATEST_STATUS — QIR-KERNEL-2.0 Overnight Closure

更新时间：2026-12-11 21:35 +08:00

## K01 Phase A 完成首测（本环境首次 25-steps 官方数据）

| 配置 | cold | hot p50 | denoise p50 | SHA 一致性 |
|---|---:|---:|---:|---|
| 1024²/25 | 23.740 s | 23.817 s | 23.361 s | 全部 = b562366a57bf6640 |
| 1024²/40 | 37.709 s | 38.092 s | 37.669 s | 全部 = 9de9c9181311459d（跨会话与 W08 一致）|
| 2048²/25 | 137.321 s | 137.500 s | 135.900 s | 全部 = f34c541b0352212f |
| 2048²/40 | 217.673 s | 219.179 s | 216.897 s | 全部 = 90612f4f024aab30（跨会话与 W08 一致）|

- 步数线性度：25/40 = 0.625 理论 vs 实测 denoise 比 0.624（1024²）/ 0.627（2048²）。
- 峰值驻留（24,536 − vfree_min）：23.98–24.26 GiB（1 Hz 采样下界）。
- 每步成本：1024² 0.934 s/step；2048² 5.436 s/step（4× tokens → 5.82×，超线性部分为 attention 二次项）。

## 阶段状态

| Gate | 状态 | 说明 |
|---|---|---|
| K00 | **PASS（初版）** | 报告+manifest 已提交 git |
| K01 | **Phase A PASS**（16/16）；Phase B（3c/2w/10h）排队 | 账本 `~/qir/k20/evidence/K01/` |
| K02 | **环境 90%** | 权重迁移+SHA 对账完成；torch wheel aria2c 下载中（~6 min）；K02_C1 排队待 DEPS_DONE |
| K03 | **trace 采集中** | 单请求边界 census + host-gap 分析 |
| K06 | **kernel 编译完成** | 真实 shape（M=4352/16768 × QKV/O/FFN）排队 GPU |
| K04/K05/K07–K11 | 排队/脚本就绪 | K10+K05 合并脚本、K09 24-prompt 集已冻结 |

## 关键决定记录

1. 20-steps 历史 → HISTORICAL_DIAGNOSTIC_ONLY；口径修正见 K00 §3。
2. p50 线性插值协议先冻结（K00 §3.6）。
3. C0 = ComfyUI bf16 标准路径；C1 = int8_convrot（与 Radiance IQ8R 同为 8-bit 旋转量化家族，PRACTICAL_PIPELINE_COMPARISON）。sampler = euler/simple/cfg1（官方 Qwen-Image-2.1 模板；Radiance = FlowMatchEulerDiscreteScheduler 等价配置，引擎默认）。
4. GitHub 慢路由 → 复用 X01 本地 ComfyUI 0.43.0（b5a4321）；torch 走 aria2c 16 连接（15 MiB/s）。
5. 引擎自报 ReBAR 未开启（kernarg 走 pinned host 跨链路）— K03 归因关键候选。

## GPU 队列（串行）

1. ~~K01 Phase A~~ ✓
2. K03 trace（3 请求）→ 运行中
3. K06 microbench（真实 shape）
4. K02 C1 phase A（等 torch）→ K02 C0 phase A
5. K01 Phase B → K10 稳定性（含 K05 取证）→ K09 批量

