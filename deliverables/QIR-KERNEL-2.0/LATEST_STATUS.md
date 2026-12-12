# LATEST_STATUS — QIR-KERNEL-2.0 Overnight Closure

更新时间：2026-12-11 22:20 +08:00

## 已完成 Gate（详见各报告）

| Gate | 状态 | 关键结果 |
|---|---|---|
| K00 基线冻结 | **PASS** | 全 SHA 对账（binary/lib/model/环境） |
| K01 Phase A | **PASS**（16/16） | 首个 25-steps 官方数据；Phase B 运行中 |
| K03 DiT 归因 | **PASS** | 10,590 dispatch/图；host 间隙≈0（执行受限）；有效 72–76 TOPS |
| K04 数值 | **PASS** | selftest 627 ok / 0 数值失败；attn_dense h768/1152 ✓ |
| K06 W8A8 | **PASS** | 65,536 点 0 失配；朴素 1.22–2.05× vs 同构 bf16 |
| K07/K08 | **负面结论（有据）** | 无安全优化窗口；产品建议 ReBAR/原生 Linux |
| K02 ComfyUI | **进行中** | C1 cold 44.2s ✓（warm/hot 重测中）；C0 全驻留硬崩→--lowvram 重试排队 |
| K05 | 初步 | RSS 13.1 MiB/req（1024²，线性）— K10 smaps 定性 |

## 通宵 GPU 队列（全部 PID 链自动推进）

1. **overnight3**（运行中）：~~K01 Phase B~~ ✓（23:06 完成，rc=0）→ ~~K10~~ **失败 rc=1**（gen() 参数错位 + set -u，0 图；已修复，chain4 重跑）→ K09 Radiance 144 批（运行中，~23s/张@1024）
2. **chain4 主链**（等待 overnight3）：K10 修复版 → C1 完整(16) → K09 ComfyUI 1024×72 → C0 --lowvram(12)

## 重要测量学发现（Phase A vs B）

Phase A 的 2048² 数据受主机下载流量（aria2c 15MiB/s）干扰：Phase B（安静主机）2048²/25 = **125.8s**（A: 137.5，-8.5%）、2048²/40 = **200.3s**（A: 219.2，-8.7%），SHA 不变。**最终基线以 Phase B 为准**，A 标记为 HOST_CONTENDED。

## 关键事故与处置记录

1. C0 bf16 全驻留 → 24GB 不容 → 服务器 abort（真实产品约束，--lowvram 为 24GB 标准配置）。
2. ComfyUI 图缓存陷阱 → warm/hot 用偏移 seed（X01 v1.3 纪律）。
3. torch WSL2 abort → `ROCPROFILER_REGISTER_ENABLED=0`。
4. 两个 k02 实例竞争 → 全清理后单实例重跑。


