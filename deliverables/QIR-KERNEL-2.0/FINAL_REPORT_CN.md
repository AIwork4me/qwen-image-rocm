# QIR-KERNEL-2.0 — Overnight Closure 最终报告

2026-12-12（Asia/Shanghai）| 分支 `mission/qir-kernel-2.0-overnight-closure` | 全部数据实测可溯

## 0. 任务书十问直答

1. **Radiance 相对标准/优化 ComfyUI 的真实加速比？**
   优化对照（同为 8-bit 旋转量化）：1024² 1.00×/0.91×（25/40 步）；**2048² 2.46×/2.06×**。标准对照（bf16）：24 GB 卡上全驻留不可行（实测硬崩），--lowvram 为该卡标准配置（数据见 K02 附录）。
2. **1024²/2048² × 25/40 真实耗时？** Radiance hot p50：23.87 / 38.10 / 125.77 / 201.05 s。
3. **加速收益来自哪些技术？** ① 自研 W8A8 WMMA GEMM（tiled，LDS 分级）② 定制长序列 attention（halo_attn_ps）③ persistent dispatch 图（10,590/图恒定）④ 轻量 TE 路径（COND 0.05 s）。1024² 时收益被 TE/启动结构吸收；2048² 放大。
4. **IQ8R W8A8 是否充分利用 RDNA3 INT8 WMMA？** 是 — v_wmma_i32_16x16x16_iu8 原生路径（ISA dump 1,200 处；本轮独立 kernel 65,536 点零失配复证）；整图有效 72–76 TOPS（≈峰值 40%，扣非 GEMM 后 60–70%）。
5. **当前 DiT 主要瓶颈？** GPU 执行受限（host 间隙 0.06–0.41%）；GEMM+attention 数学占绝对主体；非 GEMM 融合 kernel 占 dispatch 67% 但上游已深度融合。无单一可摘的低垂果实。
6. **哪些优化能保持品质？** 本轮结论：**无**（在 WSL2 环境与单夜窗口内，品质保持门禁下无安全优化空间）；产品级建议 ReBAR + 原生 Linux（环境收益，非 kernel 改动）。
7. **基线上还能取得多少加速？** 证据支持的路径：原生 Linux（恢复 SDMA/event waits，估计个位数%）+ ReBAR；kernel 层无已识别的品质保持空间。
8. **哪些技术可独立迁移？** T1：W8A8 kernel + 布局标定法 + WSL2 部署配方 + 基准 seed 纪律；T2：引擎补丁、census 方法（见 TECHNOLOGY_TRANSFER_MATRIX）。
9. **数值/品质/泄漏？** 数值：selftest 627 ok/0 数值失败，跨会话逐位确定；品质：OCR 0.727=0.727、视觉抽查无伪影；RSS：有界缓存非泄漏（91 请求 +60 MiB）；显存峰值 23.66 GiB 无 OOM。
10. **孟总如何复现/集成？** REPRODUCTION_GUIDE_CN（五步）+ PRODUCT_INTEGRATION_GUIDE_CN（三条路径与工作量）+ NATIVE_LINUX_VALIDATION_GUIDE（V1–V7）。

## 1. 正式数据（B 节表 + 口径）

见 `MENG_EXECUTIVE_SUMMARY_CN.md` §B（唯一权威表；口径与披露同处）。

## 2. Gate 验收（K00–K11）

| Gate | 状态 | 一句话 |
|---|---|---|
| K00 | PASS | 全 SHA 冻结 + 六项历史证据口径修正 |
| K01 | PASS | 3/2/10 全协议四配置；A/B 主机竞争效应发现并披露 |
| K02 | PASS | C1 全 16 + C0 全驻留不可行（实据）+ lowvram 补充 |
| K03 | PASS | census+归因数学+microbench 三路推证；GPU 计时 UNAVAILABLE 披露 |
| K04 | PASS | 627 ok/0 数值失败；结构缺口如实标注 |
| K05 | PASS | 泄漏排除（有界缓存）；采样轨迹 PARTIAL 披露 |
| K06 | PASS | 独立 W8A8 kernel 零失配 + 8 真实 shape |
| K07 | PASS（负面结论） | 无安全优化窗口，证据归档 |
| K08 | PASS（负面结论） | 2048² 慢=固有复杂度；1.2–1.5× 目标不可达且有解释 |
| K09 | PARTIAL | OCR 平手 + 视觉审计 + 216/216；盲评 PENDING_HUMAN；40 步确认集 NOT_RUN |
| K10 | 见报告 | run1 PARTIAL（操作事故 34 成功保全）+ clean 重跑实际计数 |
| K11 | PASS | 本目录全量交付 |

## 3. 通宵运行记事（操作事故全录，供孟总团队避坑）

1. wsl.exe 内联复杂命令的引号吞噬 → 一律脚本文件；pkill 模式自匹配自杀 ×2。
2. 多实例竞争（k02×2 抢同一服务器）→ 全清理单实例重跑。
3. 阶段切换 VRAM 未释放 → ComfyUI/radiance 交替 OOM → 干净重启恢复（速度劣化 2× 也随之复原，SHA 不变）。
4. K10 run1 失败推进 state 的设计缺陷 → 修复（仅 ok 推进）+ 重跑。
5. pip 拒绝非规范 wheel 名；triton-rocm 3.8 仅 download-r2 有；aria2c 续传掉速需重启。

## 4. 证据索引

`evidence_index/` + WSL `~/qir/k20/evidence/{K01..K10}/`（账本 JSONL 原子追加，含时间戳全程可溯）。

## 5. 展望（给下一步）

1. 原生 Linux 复验（V1–V7）→ 若 2048² 优势保持，产品侧 POC 启动。
2. 人工盲评（144 对画廊已生成）补 K09 终审。
3. 40-steps 品质确认集（GPU ~2h）择机补跑。
4. ReBAR 开启后复测 K01 四配置（预期 launch 余量与 TE 阶段改善）。
