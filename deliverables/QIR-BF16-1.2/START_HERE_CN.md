# START HERE — QIR-BF16-1.2-FINAL 交付入口

**给孟总**：先读 [FINAL_EXECUTIVE_SUMMARY_CN.md](FINAL_EXECUTIVE_SUMMARY_CN.md)（12 问），
要动手直接看 [QUICK_START_5MIN_CN.md](QUICK_START_5MIN_CN.md)。

**给工程师**：
1. `release/` — install/doctor/validate/benchmark/rollback + native_linux/ 验收套件（含 F0 可注入对照）
2. `product/attention/a7_v2/` — 组件本体（唯一配置源 `a7_config.json`；三模式 dispatcher；28/28 回归）
3. `rankings/` — FINAL TOP-3 / 全候选裁决 / 最佳组合 CSV
4. `reports/F0*` — FINAL 各方向最终报告（F01/F02/F04/F05*/F07/F08/F09-11/F12）+ M2 历史（AQ/RD/XF）
5. `research/` — 可复现实验源码；台账 `FINAL_*.json / EXPERIMENT_REGISTRY.json / CANDIDATE_REGISTRY.json`
6. `evidence_index/` — E0001–E0020 原始证据

**一句话结论**：保持 BF16 精度与数值语义下，**唯一合格且值得产品化的加速 = A7 自研 Triton Flash
Attention**——对公开 ComfyUI 默认注意力路径块级 **1.14×→1.53×**（随分辨率增大）、算子级 **2.13×→2.42×**；
STRICT 变体与自研基线逐位一致。GEMM 调优/Packed QKV/Radiance 原生/FFN 融合经真实实验**全部负结果或
块级无收益**——没有凑数的第二、三名（HIP Graph +3–7% 为边缘候选，静态形状约束大）。

**状态**：科研 RESEARCH_COMPLETE（E0001–E0020 零事故）；组件 RESEARCH_PASS /
READY_FOR_CUSTOMER_NATIVE_VALIDATION；PRODUCTION_QUALIFIED 与图像品质验收未授予（待你侧 Native Linux N01–N05
与 F0 A/B——`release/native_linux/native_linux_benchmark.sh f0ab` 即可自测解锁）。
