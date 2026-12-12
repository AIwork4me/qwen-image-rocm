# LIMITATIONS — 本轮证据的边界（必读）

1. **WSL2 ≠ 原生 Linux**：全部物理数据来自 WSL2（无 /dev/kfd、无 SDMA copy lane、host 等待为信号轮询、kernarg 走 pinned host）。不得作为原生 Linux 产品性能引用。
2. **无 per-kernel GPU 计时**：rocprof 前端在 WSL2 不可用；K03 的时间占比由 dispatch census + FLOP 数学 + microbenchmark 三路推证（标注 INFERRED 的部分）。
3. **VRAM 峰值为下界**：1 Hz 外部采样可能漏掉瞬时峰值。
4. **P50 样本量**：Phase A 每格 n=1–2；Phase B 扩至 3/2/10（cold/warm/hot）。2048²/40 的 cold n=3、hot n=10 后仍标注 ±stdev。
5. **ComfyUI 对照口径**：PRACTICAL_PIPELINE_COMPARISON（int8_convrot vs IQ8R 同族但不同实现）；bf16 标准路径在 24GB 卡上需 --lowvram（全驻留会硬崩，本轮实测）。跨引擎初始 latent RNG 不同，像素级对比不存在。
6. **品质评测覆盖**：主协议 25 steps；40 steps 确认集未全量执行（按任务书 §12.1 分层）。人工盲评 PENDING_HUMAN_REVIEW（无人值守夜班无法执行）。
7. **K07/K08 优化**：本轮无新增品质保持优化合入（R1=R0）；负面结论的证据边界见 K07 报告 §1。
8. **模型许可**：Qwen-Image-2.1 权重许可为非 Apache 项（license: other）；本任务为科研用途，商业授权未调查（任务书 §0.1 明确豁免）。
9. **20-steps 历史数据**：全部 HISTORICAL_DIAGNOSTIC_ONLY。
10. **断言与证据对账**：任何"PASS"仅对其证据文件覆盖的范围成立；未列证据的主张默认 NOT_RUN。
