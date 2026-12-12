# START HERE — QIR-BF16-1.2-M2 交付入口

**给孟总**：先读 [MENG_EXECUTIVE_SUMMARY_CN.md](MENG_EXECUTIVE_SUMMARY_CN.md)（2 页，12 问），
要动手直接看 [QUICK_START_5MIN_CN.md](QUICK_START_5MIN_CN.md)。

**给工程师**：
1. `release/` — install/doctor/validate/benchmark/rollback + native_linux/ 验收套件
2. `product/attention/a7_v2/` — 组件本体（README_CN.md 有完整边界说明）
3. `reports/` — 全部科研报告（AQ01–AQ09 / RD01–RD05 / XF01–XF05 / M200）
4. `research/` — 可复现实验的探针与内核源码（E0009–E0012 对应文件名即实验号）
5. `MISSION_STATE.json` — 门禁实时台账

**一句话现状**：A7 v2 attention 完成 WSL2 全链科学准入（STRICT 变体与基线逐位相同且
−32.5%）；F0 同机对照待您授权或 Native Linux 自测；Native Linux 验收工具已备好。
