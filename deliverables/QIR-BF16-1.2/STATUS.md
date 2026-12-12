# MISSION QIR-BF16-1.2 状态账本

- 分支：`mission/qir-bf16-1.2-memory-bounded`（基于 `216ffa6` = QIR-BF16-1.1 HEAD）
- **Draft PR：https://github.com/AIwork4me/qwen-image-rocm/pull/26**（继承 PR #25 → 1.1 → 本任务）
- 平台：WSL2 Ubuntu 24.04.3 + RX 7900 XTX (gfx1100, 24536 MiB) + ROCm 10.2（venv wheel 栈）
- 启动：2026-12-12 11:20 (+08:00)

## 阶段状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| S00.1 死机根因 | **PASS** | 三连挂取证（H3 为本次新发现：服务器路线 attrib_run2 死于同一边界）；ROOT_CAUSE=HARDWARE_MARGINAL_FAULT_PRIMARY, 组件 UNCONFIRMED |
| S00.2 环境准入 | **PASS** | ROCM_10_2_GATE 复核；关键配方 ROCPROFILER_REGISTER_ENABLED=0 固化 |
| S01 安全监督器 | **PASS** | 8 门禁 + 熔断 + 账本 + 宿主观察者；S01.5 故障注入 22/22 PASS |
| S00 GPU 健康冒烟 | **PASS** | E0001/E0002 受监督执行；gfx1100 ISA BF16 数据通路证据 |
| S02 Radiance 普查 | **PASS** | 2.9.0 = 上游最新（2026-12-10）；BF16 普查 + 转移矩阵（40+ 项 T1-T4 裁决，全部 NOT_RUN 待真机） |
| S03 Replay Harness | **PASS** | V2 Registry（7 画幅×11 角色×5 工作点）+ bench_common + capture 工具；D2 级 |
| S04 GEMM 库对照 | **首轮完成** | E0003 G0（9 Shape，94–100 TFLOPS）+ E0004/E0006 G4 TunableOp（全 9 Shape；方阵 +12.2%/deep-K +7.5%/RLG-to_q +6.0%，大矩形无收益）；热启动调优路径验证；G1–G3/G5–G8 待后续批次 |
| S06 Attention | **首轮完成** | E0005 oracle 验证 + 四工作点物化量化（2.0–37.1GiB math 全 REJECT）；**E0007 A7 Triton FA v1 PASS**（正确性含真实工作点；性能 BDU 6.1/UPL 24.5/RLG 110.4ms；BN64 消融 1.47×） |
| S05/S07–S12 | NOT_RUN | A7 v2 优化、libr3d 10.2 重建、融合链为下阶段 |

## 门禁

```
GPU_HEALTH_GATE=PASS  ROCM_10_2_GATE=PASS  MEMORY_SAFETY_GATE=PASS
REAL_SHAPE_REPLAY_GATE=PASS(D2)  RADIANCE_SOURCE_CENSUS_GATE=PASS
GEMM/ATTENTION/FUSION/BLOCK_CORRECTNESS_GATE=NOT_RUN
```

## 已发生事故

- 无新增 GPU 事故（监督器下 E0001–E0004 全部 vram_recovered=true）。
- 历史事故（H1–H3，2026-12-12 上午）见 S00 报告。

## 资产不可访问记录

- 七份实测资料原文：仍不可访问（同 1.1）
- 孟总真实 F0 源码：不可访问；F0 等价配方 = census 所用 SDPA 路径
- flash_attn/AITER/AOTriton 10.2 wheels：venv 未装（候选获取渠道 stable.repo.amd.com whl-next）
- Radiance libr3d 10.2 重建：未做（S04 计划项）

---
# M2 增量（2026-12-12 下午）

- **E0009–E0012 全部完成**（受监督，零机器事故；1 次监督器误报跳闸经证据授权解除并修复分类器）
- AQ01–AQ09 全链：消融/统计/资源/数值/Shape/封装 → 见 M2_MILESTONE_REPORT_CN.md
- **头条**：RLG2752 配对 1.668× [1.656,1.680]；STRICT(T4) 与 v1 逐位相同 −32.5%；stages=4 悬崖闭环（spill 3–5×）
- AQ02 F0 同机 = BLOCKED_BY_ASSET_ACCESS（9zzg 仓私有）
- 产品包 product/attention/a7_v2 + release/ 工具 + native_linux/ 验收套件交付
- HEAD=7aa3b8e 已推送 GitHub；bundle 备份验证
