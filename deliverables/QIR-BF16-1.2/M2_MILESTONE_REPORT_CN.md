# QIR-BF16-1.2-M2 里程碑报告（A7 v2 科学准入 · Radiance 深研 · 渐进商品化）

**日期**: 2026-12-12　**HEAD**: 7aa3b8e（已推送 GitHub）　**实验**: E0009–E0012（全部受监督，零机器事故）

## 0. 执行摘要

M2 在 1.2 基线上完成了 A7 v2 的**完整科学准入链**：三因子消融（逐位锚定 100%）→
3 进程配对统计（四工作点全部显著）→ 编译期资源与 ISA 分析（stages=4 悬崖闭环）→
严格数值链（P 因子被证明**逐位透明**，STRICT 变体由此诞生）→ Shape/编辑语义覆盖 →
独立产品包 + release 工具 + Native Linux 验收套件。同机 F0 对照因产品仓库私有
BLOCKED（解锁路径已给孟总）。历史"1.72×"修正为 **1.668× [1.656,1.680]**（RLG2752，
配对 t 检验）；BDU 小 Shape 时钟噪声案例（1.69×→1.253×）作为方法学成果归档。

## 表 A：A7 v2 科学准入（性能主表）

| Shape | A7 v1 | A7 v2 PERF | F0 同机 | 加速比(vs v1) | 95% CI | 数值等级 |
|---|---:|---:|---:|---:|---|---|
| BDU1024 4096×4340 | 6.29ms | 5.15ms | **BLOCKED** | 1.253× | [1.225,1.280] | E2 / STRICT=bitwise-v1 |
| UPL1920 8160×9001 | 28.15ms | 17.73ms | **BLOCKED** | 1.643× | [1.597,1.689] | 同 |
| BDAportrait 12288×12537 | 54.38ms | 38.82ms | **BLOCKED** | 1.359× | [1.333,1.385] | 同 |
| RLG2752 16512×18428 | 121.02ms | 72.74ms | **BLOCKED** | **1.668×** | [1.656,1.680] | 同 |

F0 同机不可用 → 标 BLOCKED，未填历史数据冒充（任务书 §16 红线遵守）。

## 表 B：三因子消融（RLG2752，E0009 八格）

| 因子 | 独立收益 | 组合收益 | ISA 证据 | 资源变化 |
|---|---:|---:|---|---|
| P 软件流水 (s2→s3) | **−32.4%** | −32.0% (自 T3) | 循环按 stages 展开（wmma=128×stages）；LDS 32→64KB | spill 66–139，甜点 |
| M 免掩码 | −17.9% (@s2) / −4.2pp (@s3) | 与 E 拮抗 +9.9pp @s2 | 全块循环免 where/掩码 load | 双循环体指令翻倍 |
| E exp2 | −3.1% (@s2) / −6.4pp (@s3) | 三因子 −39.6% (T7) | **v_mul_f32 −46 条**（log2e 预乘消除；AMD v_exp_f32=2^x） | 无资源变化 |
| stages=4 | — | **+128% 劣化** | VGPR 256 饱和→spill 469–647→scratch 1760 条 | PERFORMANCE_CLIFF |
| stages=5 | — | 编译拒绝 | LDS 128KB>64KB | COMPILE_RESOURCE_REJECTION |

## 表 C：Radiance 原生技术（源码级，2.9.0 仍最新）

| 技术 | 源码位置 | BF16 适用 | 实测收益 | 迁移裁决 |
|---|---|---|---:|---|
| 软件流水（GPREV 家族） | halo_attn_gen.hip / r3d vocab wmma | ✅ | −32%（A7 P 因子复现） | **TRANSFER_DONE** |
| LDS pitch+1 staging | r3d_vocab_bf16_wmma.hip | ✅ | 未单独测 | TRANSFER_READY |
| 128×128 宏 tile 8-wave 列切分 | 同上 | ✅ | 未测（GEMM 域） | RESEARCH_READY |
| BTS SGPR 块表 | attn prefill 家族 | 部分 | 未测 | RESEARCH_ONLY |
| f32 累加 WMMA 基元 | rad_gpu_wmma_gfx11.h | ✅ | A7 ISA 同基元实证 | 已同源 |
| 量化全家（IQ8R/K6/I8/...） | 多处 | ❌ 红线 | — | REJECTED |

## 表 D：BF16 GEMM（S04 继承 + M2 状态）

| Shape | 原始实现 | 官方库最优 | Radiance | 自研候选 | 最终胜出 |
|---|---:|---:|---:|---:|---|
| RLG gate_up (8160×24576×4096 等) | torch.mm 94–97 TFLOPS | +TunableOp 逐 Shape +0–6% | NOT_RUN | NOT_RUN | **rocBLAS+TunableOp（按 Shape）** |
| 4096³ 方阵 | 86.1 TFLOPS | **+12.2%** | NOT_RUN | NOT_RUN | TunableOp |
| deep-K down | 92 TFLOPS | +7.5% | NOT_RUN | NOT_RUN | TunableOp |

## 表 E：Subgraph / Block（如实：未执行）

| 模块 | 原始耗时 | 优化耗时 | 加速比 | 数值 | 峰值显存 |
|---|---:|---:|---:|---|---:|
| 单 DiT Block 重放 | NOT_RUN | NOT_RUN | — | — | —（框架就绪，R0–R6 设计冻结） |

## 表 F：商品化技术转移

| 组件 | 产品价值 | 集成方式 | 当前准入 | 剩余工作 |
|---|---|---|---|---|
| A7 v2 STRICT | −32.5% attention，零数值成本 | dispatcher+fallback | WSL2 COMPLETE | Native Linux A/B |
| A7 v2 PERF | −39.6% attention | 同上 | WSL2 COMPLETE（E2） | 同上+品质验收 |
| TunableOp 热库 | 逐 Shape +6–12% GEMM | env+csv | WSL2 已验 | Native 重测 |
| Native Linux 套件 | 验收自动化 | 5 脚本 | 交付待跑 | 孟总执行 |
| QKV packed / FFN 组合 | 待测 | 待测 | SOURCE_ANALYSIS | GPU 基准 |

## 表 G：原任务书 S00–S12 覆盖

| 项 | 状态 | 证据 | 缺口 / 阻塞 | 下一步 |
|---|---|---|---|---|
| S00 安全 | Completed | 三连挂取证+监督器 22/22 | — | — |
| S01 监督器 | Completed | E0001–E0012 全程；M2 修 1 个分类器误报（留档） | — | — |
| S02 Radiance 普查 | Completed | census + M2 版本复核（2.9.0 仍最新） | — | — |
| S03 重放框架 | Completed | V2 Registry + bench_common | — | — |
| S04 GEMM | **首轮完成** | E0003/4/6 | G2/G3/G5/G6/G7 未跑 | RD03 排期 |
| S05 参考实现研究 | Merged | A7 因子化内核+AQ05 承接 | — | — |
| S06 精确 attention | **M2 COMPLETE** | E0007/8/9/10/12 | F0 同机（私有） | Native Linux |
| S07 QKV 融合 | 源码分析 COMPLETE | XF01 | GPU 组合基准 | 排期 |
| S08 FFN 融合 | 源码分析 COMPLETE | XF02 | 同上 | 排期 |
| S09 Block 重放 | 框架 READY | XF03 | R0–R6 未跑 | 排期 |
| S10 显存/VAE | 纪律维持 | XF05 | 按红线不预投入 | Native Linux |
| S11 验证收口 | **AQ 线 COMPLETE** | E0009–E0012 | Block 级+产品级 | XF03/N 阶段 |
| S12 产品移交 | 产品包 COMPLETE | product/+release/ | Native 验收 | 孟总侧 |

## 门禁终局台账（§15 全量）

```
MACHINE_SAFETY_GATE        = PASS（E0001–E0012 零事故；微基准域全天安全复核）
ROCM_10_2_GATE             = PASS（torch rocm10.2 栈；系统工具链 7.2.4 差异已记录）
EVIDENCE_INTEGRITY_GATE    = PASS（M200 双写核对+SHA256+bundle verify+push 完成）
A7_V2_REPRODUCIBILITY_GATE = PASS（3 进程配对，四工作点 CI 显著）
A7_V2_SAME_STACK_F0_GATE   = BLOCKED_BY_ASSET_ACCESS（解锁路径已交付）
A7_V2_FACTORIAL_ABLATION_GATE   = PASS（8 格+逐位锚 100%）
A7_V2_RESOURCE_ANALYSIS_GATE    = PASS（STATIC；stages4/5 闭环）
A7_V2_NUMERICAL_GATE            = PASS-math（E2；STRICT=bitwise-v1）
A7_V2_SHAPE_COVERAGE_GATE       = PARTIAL（4wp+尾块+语义矩阵；3 分辨率待 D3）
A7_V2_PACKAGING_GATE            = PASS（独立包+守卫+验收+回滚）
RADIANCE_SOURCE_CENSUS_GATE     = PASS
RADIANCE_NATIVE_GEMM_GATE       = NOT_RUN（加载路径就绪）
RADIANCE_NATIVE_ATTENTION_GATE  = NOT_RUN（同上）
BF16_GEMM_GATE                  = PARTIAL（G0/G4 完成）
QKV_FUSION_GATE / FFN_FUSION_GATE = SOURCE_ANALYSIS_COMPLETE
DIT_BLOCK_REPLAY_GATE           = NOT_RUN（框架就绪）
EXACT_CACHE_GATE                = SOURCE_VERIFIED
MEMORY_OPTIMIZATION_GATE        = NOT_RUN（红线：无瓶颈证据不投入）
PRODUCT_ADAPTER_GATE / INSTALLATION_GATE / ROLLBACK_GATE = PASS（工具真实可用）
LICENSE_GATE                    = PASS（MIT+NOTICE；上游贡献候选清单在案）
NATIVE_LINUX_GATE / FULL_IMAGE_QUALITY_GATE = NOT_RUN（套件交付待孟总）
```

**总裁决：`RESEARCH_PASS + TRANSFER_READY`（A7 v2 attention 组件）；
PRODUCTION_QUALIFIED 未授予（按任务书 WSL2 不得提前）。**

## 方法论副产物（科学价值）

1. 跨进程漂移 10% 实证 → ABBA 配对协议必要性证明（BDU 时钟噪声案例）；
2. "逐位锚定因子化内核"方法：消融实验的忠实性可被逐位验证；
3. 编译期资源预检否决规则（LDS>64KB / spill>300）可静态排除劣化配置；
4. 监督器误报分类学：`CUDA error: device` 前缀歧义 → 修复留档（对未来所有任务生效）。
