# QAF24–QAF26 — 公平性、性能归因与回归/Dispatch 裁决记录

## QAF24 Baseline Fairness — 双口径披露

### Track P（Production Configuration）
- A7 侧：冻结冠军配置 BM128/BN64/w8、T4(STRICT)/T7(PERF)，与产品包 a7_config.json 一致；
- R0 侧：产品参数 product_free_mib=5120（模拟 DiT 推理时剩余显存 → 其自然 query chunk 尺寸）
  + **监督器安全上界 safe_chunk_score_mib=512**。后者使 R0 比产品真实 sub_quad 略慢
  （更小的 query chunk = 更多次 launch）→ **对 R0 不利、对 A7 的加速比偏保守**（方向性披露）。
- F0 侧：BLOCKED（QAF03）——Track P 的 F0 臂在孟总侧 f0ab 套件关闭。

### Track T（Tuned Configuration）
本轮**零调优预算对称**：双方 tile/块尺寸均未重搜（如实记录，非隐藏）。
A7 侧历史调优完整披露：E0009 三因子全搜索（2^3 格 × 真实工作点，逐位锚定）+
E0011 静态资源审计（VGPR/LDS/spill/ISA 计数）；R0 侧产品 chunk 逻辑为显存驱动启发式，
无搜索空间记录（ComfyUI 上游行为）。因此本报告**不声称**"双方算法的公平极限竞争"，
仅声称"产品形态配置下的对照"。

## QAF25 A7 性能来源 — 仅引编译产物证据（E0011 复核有效）

已有 .hsaco→llvm-objdump ISA 证据（E0011，本轮不新增满载，静态复核引用）：
- 全配置 VGPR=256 饱和；stages=3 恰用 64KB LDS（hw 上限）；
- stages=4 悬崖 = spill 469-647（3-5×）→ scratch 1760 条指令（非崩溃，资源悬崖）；
- stages=5 = LDS 128KB > 64KB 编译拒绝；
- E 因子 ISA：v_mul_f32 237→191（log2e 预乘消除），v_exp_f32 原生 2^x；
- P 因子 = 主循环按 stages 展开（wmma=128×stages 软件流水）。
性能归因结论（算子级，vs R0 公开参考）：P 软件流水主导（-32.4%）、M 免掩码次之
（stages2 下 -17.9%）、E 最小（-3.1%）——来源 E0009 三因子消融，本轮 E0022 时间
签名一致（STRICT≈T4、PERF≈T7 相对关系复现）。
**无任何"根据函数名推断硬件指令"的声明**；wmfma/wmma 使用以 ISA 反汇编为准。

## QAF26 回归与 Shape-aware Dispatch — E0035 探针 + 继承 guard 链

探针（E0035，预注册）：
1. 短序列 Q∈{256,512,1024,2048}：A7 vs R0 p50 —— 检测短序列退化；
2. 非连续 D 维输入：内核 wrapper 必须 assert 拒绝（E0012 布局缺陷的 guard）；
3. 极端值数值（±8×/0.02× 混合幅度）：NaN/rel_l2 门禁；
4. 尾块 KV%64∈{0,1,63}：vs fp32 分块参考。

Dispatch 候选规则（预注册，保守）：
- 默认 F0（产品现状不变）；
- A7 仅在**已获正式资格**的 shape/配置允许启用（本轮资格=vs R0 的 WSL2 研究资格，
  非产品资格）；
- 未知 shape/dtype/架构 → 产品 dispatcher.py guard 链回退（stride_d==1 检查、
  D==128、B==1、allowlist 命中、PRODUCTION 模式四类记录 + 工件哈希）；
- 禁止插值推断入 allowlist（沿用 CANDIDATE_REGISTRY 静态 veto 规则）。
- 本轮不修改产品默认配置（未获 Native Linux 资格，维持 F0 启用）。
