# QIR-KERNEL-1.1 晨报

**一句话结论：** 本轮真正提升了 RDNA3 DiT 单步性能——最有效的技术是 **XOR-swizzled LDS + 128-bit 对齐 fragment load 的 128×128×128 INT8 WMMA GEMM，叠加 Fused QKV**；1024² DiT 7.400→7.054 s（−4.68%），cached step 918→874 ms；2048² DiT 41.392→40.198 s（−2.88%），**位级/像素完全一致**，质量保持；**值得迁移到 RX 7900 XTX**（需重编译、重调优和物理验证）。

## A. 十个 Work Package 完成矩阵

| WP | 状态 | 真实成果 | 实测数 | 通过 | 失败/负 | 剩余问题 | 证据 |
|---|---|---|---:|---:|---:|---|---|
| GPU00 | PASS | 框架 + 基线冻结 + 1.0 审计 | 6 profiles | 6 | 0 | doctor 权重集工具 bug | `docs/qir-kernel-1.1/GPU00_BASELINE_REPORT.md` |
| GPU01 | PASS | 1024/2048 profiler、roofline | 6 profiles | 6 | 0 | 2048 attention 38.8% | `GPU01_PROFILING_REPORT.md` |
| GPU02 | PASS | PR338/340/380 复验、sweep 修复、Triton 工具链 RCA | 9 sources | 4 | 5 | Triton B06 BLOCKED_TOOLCHAIN | `UPSTREAM_PR_REPRODUCTION_MATRIX.csv` |
| GPU03 | PASS | MLP autotune、XOR 赢家、集成 | 110 config-runs | 90.3 TOPS | 多数 tile 负 | 2048 <2% | `GEMM_TILE_SCOREBOARD.csv` |
| GPU04 | PASS | ISA、LDS/VGPR/pipeline | 22 方向 | XOR | 双缓冲/BK 负 | split-K NOT_RUN | `ISA_ANALYSIS.md` |
| GPU05 | PASS | A0/A1/A2 消融、ConvRot 保持 | 3 arms ×3 seeds | A2 | Q03-Q09 未跑 | 量化 kernel 未改 | `QKV_SHARED_ACTIVATION_ABLATION.csv` |
| GPU06 | PASS | sweep 修复 + BF16 恢复 | 4 shapes | 40-step 53.68s | Tier R | 数值门禁 | `GPU06_BF16_REGRESSION_RCA.md` |
| GPU07 | PASS | 2048 attention/显存 Pareto | 6 variants | 24GB proxy | forced CK R | 自定义 attention 未跑 | `GPU07_HIGHRES_ATTENTION_REPORT.md` |
| GPU08 | PARTIAL | 融合审计、Graph 有据拒绝、4/6-step pilot、探索矩阵 | 12 directions | 审计 | 多数 NOT_RUN | 探索质量下降 | `GPU08_OPERATOR_RUNTIME_REPORT.md` |
| GPU09 | PASS* | 集成、图像、100/20 Soak、独立复算 | 120 gens | INT8 S (1024+2048) | BF16 R | 人工评审/CI | `reports/qir-kernel-1.1/` |

## B. 七组实验结果

| Group | Registered | Executed | Pass | Fail/Negative | N/A | Blocked | Not Run |
|---|---:|---:|---:|---:|---:|---:|---:|
| G1 GEMM | 22 | 21 | 11 | 7 | 0 | 0 | 1 |
| G2 Backend | 9 | 4 | 4 | 0 | 0 | 1 | 4 |
| G3 Quant | 9 | 4 | 3 | 1 | 0 | 0 | 5 |
| G4 Attention | 11 | 6 | 5 | 1 | 0 | 0 | 5 |
| G5 Memory | 12 | 6 | 5 | 1 | 0 | 0 | 6 |
| G6 Fusion/Runtime | 12 | 4 | 4 | 0 | 0 | 0 | 8 |
| G7 Exploratory | 10 | 3 | 0 | 0 | 2 | 0 | 7 |

（精确数字以 `campaign/qir-kernel-1.1/SEVEN_GROUP_COUNTS.json` 为准；NOT_RUN 不虚报为完成。）

## C. 主要性能结果

| Metric | Baseline | Optimized | Improvement |
|---|---:|---:|---:|
| MLP Gate/Up | 310.7 ms | 296.0 ms | −4.7% |
| MLP Down | 129.8 ms | 123.0 ms | −5.0% |
| INT8 GEMM TOPS | 86.0 | **90.3** | +4.9% |
| 1024² First Step（warm cached） | 918 ms | 874 ms | −4.7% |
| 1024² Cached Step | 918 ms | 874 ms | −4.7% |
| 1024² Average Step | 925 ms | 881 ms | −4.7% |
| 1024² Full DiT | 7.400 s | **7.054 s** | **−4.68%** |
| 1024² GPU E2E（Contract B） | 8.311 s | 7.965 s | −4.2% |
| 2048² Average Step | 5.157 s | 5.009 s | −2.9% |
| 2048² Full DiT | 41.392 s | **40.198 s** | **−2.88%** |
| 2048² GPU E2E | 44.809 s | 43.615 s | −2.66% |
| BF16 40-step | 63.663 s | **53.682 s** | **−15.7%**（Tier R） |
| Peak VRAM 1024² | 13.59 GB | 13.54 GB | 0 |
| Peak VRAM 2048² | 26.5–27.3 GB | 21.70 GB（tiled VAE1536，+8.1 s） | memory profile |

## D. 最佳 Kernel 创新

- 机制：XOR-swizzled LDS（`chunk ^ (row & 7)`）+ 128-bit 对齐 fragment load；
  32 KiB LDS 让每 WGP 常驻 2 个 workgroup；48×`ds_load_b128`、0 spill、176 VGPR。
- Shape：N=24576/K=4096（gate_up）、N=4096/K=12288（down）、N=4096/K=4096（QKV/out）。
- 数值：Tier S；1024²/2048² 全部像素一致。
- 上游价值：comfy-kitchen gfx11 可选 XOR tile；rocBLAS/TunableOp 最小复现；ComfyUI VAE 显存提示。

## E. 科学负结果

- 不适用 gfx1100/此形状：Dual-M、256-row、双缓冲 LDS、BK64/256、coalesced staging、4×4 warp tile。
- 已被成熟库实现：CK int8 attention、SwinGLU/AdaLN/RoPE 融合；不必重写。
- 有理论收益无实测收益：2048² fused QKV、quad/lowvram。
- 无法满足数值：BF16 TunableOp（Tier R）、forced CK（Tier R）。
- 值得停止：在 8-step Turbo 上做 TeaCache/DeepCache/First-Block 类近似（无兼容实现且风险高）。

## C2. 稳定性（真实分母）

100×1024² + 20×2048²，**0 失败**；cached step median 874 ms / 5009 ms；1024² DiT P95 7.059 s；2048² DiT median 40.194 s；首尾常驻显存漂移 −0.4 MB（无泄漏）。

## F. GPU Kernel Framework

已可用于：Qwen-Image GEMM（本轮）、其他 gfx1100 GEMM DiT（需重跑 L1/L2）、YuE2 类 GEMV（需新增 GEMV policy），其他 Radeon 架构（需重新准入）。不能直接复用 W7900 的 TunableOp/tile 缓存到 RX 7900 XTX。

## G. GitHub Delivery

- Repo: https://github.com/AIwork4me/qwen-image-rocm
- Branch: `mission/qir-kernel-1.1-full-stack-dit-compute`
- Draft PR: https://github.com/AIwork4me/qwen-image-rocm/pull/10 （stacked on PR #9）
- 最新本地/远端 HEAD、CI、报告、Kernel、Benchmark、Reproduce/Migration 指南：见 `campaign/qir-kernel-1.1/GITHUB_DELIVERY_STATE.json`（最终提交后更新）。
