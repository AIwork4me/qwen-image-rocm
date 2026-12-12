# FINAL_RESEARCH_REPORT_CN — QIR-BF16-1.2-FINAL 科研总报告

日期：2026-12-12　基线：M2 `bf9ef06`　收官 HEAD：见 F16 提交　实验：E0001–E0021（本任务新增 E0013–E0021）

## 0. 执行摘要

本轮在 M2 科学准入链之上，补齐了此前缺失的**公开实现基线（R0）**，完成了全部 18 个候选方向的真实
裁决（含 Radiance 原生内核的首次直接执行），修正了 M2 的三处科学/工程缺陷（T6-as-STRICT 误标 ×6、
GEMM "+12%" 冷启动假象、V2 注册表结构错误 ×3），并以真实 block-0 权重完成块级排名与五进程统计确认。
**最终结论：唯一合格且值得产品化的加速 = A7 自研 Triton Flash Attention（块级 1.14×→1.53×，
算子级 2.13×→2.42× vs 公开默认；STRICT 与自研 v1 逐位一致；无第三名，不凑数）。**

## 1. 任务覆盖（F00–F16 → 详见 reports/F0*）

| 任务 | 状态 | 关键产出 |
|---|---|---|
| F00 证据封存 | DONE | 审计 + 4 台账 + 镜像污染修复（80 行合成记录）+ E0012 终态更正 |
| F01 产品安全 | DONE | a7_config.json 单一配置源；三模式 dispatcher（PRODUCTION 四记录+工件哈希）；有界 F0 对照工具；28/28 CPU 回归 |
| F02 工具链 | DONE | 七门禁（5 PASS + 重建不必要 + 执行 PASS）；逐组件溯源 JSON |
| F03 工作负载 | DONE | FINAL_WORKLOAD_MATRIX（真实检查头；修正 3 处 V2 错误） |
| F04 官方 GEMM | DONE | **负结果**：rocBLAS 已最优；CK UNSUPPORTED；M2 +12% 修正 |
| F05 Radiance 原生 | DONE | GEMM 直接执行（慢 2.1–2.8×，数值正确）；注意力 ABI 不匹配；139 ELF 清单 |
| F06 Radiance-inspired | DONE | Triton GEMM 0.40–0.53×；**流水不迁移到 GEMM**；LDS 悬崖 |
| F07 Attention | DONE | R0 基线 2.13–2.42×；有限调优冻结 |
| F08 Packed QKV | DONE | NO_SPEEDUP（产品分辨率负收益） |
| F09/F10/F11 | DONE | 子图 2.0×；silu 融合块级 0.5%；graph +4.8%；compile UNSUPPORTED；cache/融合公开已有；VAE 安全 NOT_RUN |
| F12 Block 重放 | DONE | 真实权重 R0–R6 + leave-one-out：组合=单件 |
| F13 统一确认 | DONE | E0020 五进程 ABBA/BAAB |
| F14 排名 | DONE | 两榜 + 全候选裁决 + 敏感性（rankings/） |
| F15 组合包 | DONE | A7 单件 + 一键脚本实测（E0021） |
| F16 审计交付 | DONE | 本报告 + SHA256 重生 + 推送 + 机器清洁 |

原 S00–S12 映射：全部 DONE 或由上述任务收口（S04→F04-06、S06→F07、S07→F08、S08→F10、
S09→F12、S10→F11、S11→F13、S12→F15；S00-S03/S05 M2 已完成）。

## 2. 实验台账（新增）

| 实验 | 任务 | 裁决 | 一句话 |
|---|---|---|---|
| E0013 | F02 | PASS | 运行时溯源 + CK 拒绝 + TunableOp API 面 |
| E0014/14b | F04 | PASS(+PARTIAL) | GEMM 全 A/B + packed-QKV GEMM 级 |
| E0015 | F07 | PASS | **R0 公开基线 vs A7 三变体（算子级 2.1–2.6×）** |
| E0016 | F05 | PASS | **Radiance 原生 GEMM 直接执行（慢 2.1–2.8×，数值对）** |
| E0017 | F06 | PASS | Triton GEMM 消融（流水不迁移；LDS 悬崖） |
| E0018 | F12 | PASS | **真实权重块重放 R0–R6（1.14–1.53×）** |
| E0019 | F09-11 | PASS | 子图/融合/graph/compile 结算 |
| E0020 | F13 | PASS | 五进程配对统计确认 |
| E0021 | F15 | PASS | 一键脚本真实 GPU 实测 |

## 3. 方法学贡献（可复用）

1. **公开基线忠实移植**（public_attn_port.py）：安全块尺寸约束下的保守基准；
2. **真实权重安全分片重放**：safetensors 头偏移直读单 Block（不实例化模型）；
3. **跨语言位对齐数据生成**（splitmix32 受限指数，C/Python 双侧一致）；
4. **交错锚定 A/B 协议**：default 锚穿插候选，揭穿冷启动假象（修正 M2 +12%）；
5. **code object 跨版本直接执行**：7.2.4 编译 gfx1100 ELF 在 10.2 运行时正确运行；
6. 监督器镜像隔离修复 + CPU-only 产品回归范式（28 门）。

## 4. 诚实负结果清单（同样有价值）

GEMM 后端/调优全族（7 项）、Packed QKV、Radiance 原生 GEMM、Triton 自研 GEMM、GEMM 软件流水、
FFN 融合（块级）、torch.compile（UNSUPPORTED）、memory reuse（无瓶颈证据）。全部有实验号与数据。

## 5. 门禁终局

见 STATUS.md（F16 版）：科研 21 门 + 客户 4 门（PENDING）。
