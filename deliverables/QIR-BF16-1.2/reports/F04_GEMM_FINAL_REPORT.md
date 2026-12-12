# F04 — ROCm 官方 BF16 GEMM 最终报告（QIR-BF16-1.2-FINAL）

日期：2026-12-12　实验：E0013/E0014/E0014b（受监督，冻结形状，确认种子 20261212，交错锚定）

## 候选结算（G0–G6）

| 候选 | 裁决 | 依据 |
|---|---|---|
| G0 torch.mm/F.linear（rocBLAS 默认） | **基准（R0-BEST for GEMM）** | 大形状 88–96 TFLOPS；交错锚定下无可稳定超越者 |
| G1 rocBLAS 直调 | NOT_APPLICABLE | torch 默认即 rocBLAS；无独立直调价值 |
| G2 hipBLASLt（preferred_blas_library） | **NO_SPEEDUP** | 全部形状与 default 差 ≤1%（大 M）；逐位==default（flag 对 F.linear bf16 实际同路径回落）；prefix 小 M（244–1916）快 4–20%，但块级占比可忽略 |
| G3 hipBLASLt 启发式/Origami | NOT_APPLICABLE（独立面） | Origami 无 python 直调 API；经 TunableOp 的 hipBLASLt 候选已并入评测（见 G4） |
| G4 TunableOp | **NO_SPEEDUP（块级）** | 4096³ to_q +2–6%（换算法→**非逐位 E2**）；大形状 ≤1%；fresh 调优成本实测 ~1min/形状（E0014 超时取证），摊销需 ~百次以上同形状请求；M2 历史"+12%"系冷启动无锚比较假象，本轮锚定协议修正 |
| G5 CK | **UNSUPPORTED（运行时）** | E0013：`architecture supported for CK GEMM: 0`（gfx1100 拒绝） |
| G6 Triton | NO_SPEEDUP | E0017：最优配置仅 rocBLAS 的 0.40–0.53× |

## 数值分级

- default vs fp32 参考：rel2 ≈ 1.7e-3（bf16 正常舍入级）。
- hipBLASLt == default 逐位（全部形状）。
- TunableOp 换算法形状（to_q 4096/8160）：**非逐位（E2）**；其余逐位。

## 每形状最优（正式表）

| 形状(M,N,K) | default p50 | 最快候选 | Δ | 逐位 |
|---|---:|---|---:|---|
| 4096,4096,4096 | 1.579ms | tunable_db 1.485 | −6.0% | 否(E2) |
| 8160,24576,4096 | 16.808ms | hlt/db ~17.0 | +1% | — |
| 16512,4096,4096 | 5.794ms | hlt 5.674 | −2% | 是 |
| 16512,24576,4096 | 33.924ms | db 33.830 | −0.3% | 是 |
| 16512,4096,12288 | 16.184ms | default | — | — |
| modulation 2,16384,4096 | 0.230ms | db 0.192 | −17% | 是（每步一次，块级可忽略） |
| prefix 244–1916 | 0.2–0.8ms | hlt | −4…−20% | 是（每请求一次） |

## 结论

**rocBLAS 默认路径即本机最优**；一切"调优"收益 ≤ 噪声或块级可忽略。GEMM 方向不存在合格加速方案——这是重要负面结论：DiT 块的 GEMM 部分已贴近实际上限，剩余块级收益只能来自注意力/融合/运行时。
