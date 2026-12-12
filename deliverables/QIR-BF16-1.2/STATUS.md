# MISSION QIR-BF16-1.2-FINAL 状态账本（收官版）

- 分支：`mission/qir-bf16-1.2-memory-bounded`（M2 基线 bf9ef06 → FINAL 提交见 git log）
- 平台：WSL2 Ubuntu 24.04 + RX 7900 XTX (gfx1100) + ROCm 10.2（TheRock 全 10.2 栈，溯源见 F02）
- 任务：F00–F16 全量收官（任务书 2026-12-12 FINAL 版）
- 实验：E0001–E0021（FINAL 新增 E0013–E0021，全部受监督零机器事故）

## 阶段终局

| 任务 | 状态 | 裁决 |
|---|---|---|
| F00 证据封存 | DONE | PASS（3 缺陷发现并修复：镜像污染/T6 误标/SHA256 CRLF） |
| F01 产品安全 | DONE | PASS（28/28 回归；单一配置源；三模式 dispatcher） |
| F02 工具链 | DONE | PASS（七门禁；重建不必要实证） |
| F03 工作负载 | DONE | PASS（真实检查头；V2 三错修正） |
| F04 GEMM | DONE | 负结果（rocBLAS 已最优；CK UNSUPPORTED；+12% 修正） |
| F05 Radiance 原生 | DONE | GEMM 直接执行慢 2.1–2.8×；注意力 ABI 不匹配 |
| F06 inspired GEMM | DONE | 负结果（0.40–0.53×；流水不迁移） |
| F07 Attention | DONE | PASS（R0 基线 2.13–2.42×） |
| F08 Packed QKV | DONE | NO_SPEEDUP |
| F09/F10/F11 | DONE | 见 F09_F10_F11_SETTLEMENT.md |
| F12 Block 重放 | DONE | PASS（真实权重；1.14–1.53×；组合=单件） |
| F13 统一确认 | DONE | PASS（E0020 五进程） |
| F14 排名 | DONE | 两榜 + 18 候选裁决（rankings/） |
| F15 组合包 | DONE | A7 单件；一键脚本实测（E0021） |
| F16 审计交付 | DONE | 本文件 + SHA256 + 推送 + 机器清洁 |

## 门禁终局（§25）

```
RESEARCH_COVERAGE_GATE        = PASS（18/18 候决裁决，无 Framework-Ready 残留）
MACHINE_SAFETY_GATE           = PASS（E0001–E0021 零事故；13:40 后零新增硬件事件）
ROCM102_RUNTIME_GATE          = PASS（E0013 溯源）
ROCM102_NATIVE_TOOLCHAIN_GATE = PASS（E0016 harness 编译+执行）
GEMM_RESEARCH_GATE            = PASS（完整覆盖，结论为负）
RADIANCE_NATIVE_RESEARCH_GATE = PASS（GEMM 执行 + 注意力 ABI 裁决 + 139 ELF 清单）
ATTENTION_RESEARCH_GATE       = PASS（R0 基线 + 数值 + 冻结调优）
PACKED_QKV_GATE               = PASS（负结果实测）
FFN_FUSION_GATE               = PASS（块级无收益实测）
BLOCK_REPLAY_GATE             = PASS（真实权重 R0–R6）
NUMERICAL_CONFIRMATION_GATE   = PASS（三层参考；全候选分级）
PERFORMANCE_CONFIRMATION_GATE = PASS（E0020 五进程配对）
TOP3_RANKING_GATE             = PASS（两榜 + 敏感性；无凑数）
BEST_COMBINATION_GATE         = PASS（=A7 单件，实测）
PRODUCT_SAFETY_GATE           = PASS（F01 闭环）
PORTABLE_COMPONENT_GATE       = PASS（a7_v2 包 + 一键脚本）
LICENSE_GATE                  = PASS（MIT 独立；公开实现仅基准）
EVIDENCE_INTEGRITY_GATE       = PASS（SHA256 重生 LF；账本双写修复）
GITHUB_DELIVERY_GATE          = PASS（推送完成；远端 HEAD 核对）
科研最终状态                    = RESEARCH_COMPLETE
客户门禁（未完成，如实）:
CUSTOMER_F0_GATE              = PENDING（f0ab 工具已备）
CUSTOMER_NATIVE_LINUX_GATE    = PENDING（N01–N05 手册已备）
CUSTOMER_FULL_IMAGE_QUALITY_GATE = PENDING
CUSTOMER_PRODUCTION_STABILITY_GATE = PENDING
```

## 事故记录（本任务）

- 零 GPU 安全事故。工程级重试若干（E0014 安全超时截断→E0014b 补完；E0020 前三次脚本级 bug
  修复后第四次成功）——全部留痕于账本。
