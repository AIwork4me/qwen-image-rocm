# Q30 — hipBLASLt 质量约束 GEMM 与 Layout 资格（修正版）

**日期：** 2026-12-08
**最终状态：** `PARTIAL_WITH_DECLARED_LIMITATIONS`（GPU 队列已恢复，修正版 harness 通过 L2 小尺寸 TN/NN 物理自检；完整真实 Shape 重赛与受控跨库 A/B 仍需 QIR-GPU-REQUAL-1.0）
**交付影响：** QIR2.1 EXACT GEMM 表与 Runtime Guard **不变**；Q30 没有新候选获得产品准入。

**一句话回答：** 在目前可用的真实证据范围内，**没有发现任何经过本轮受控实测、比 QIR2.1 EXACT rocBLAS/Tensile 更快且 raw-byte 完全一致的 hipBLASLt 实现**；同时必须撤回上一版 Q30 的 “NN 快 36%” 结论——旧 NN descriptor 的 `opB=T` 计算了错误乘积（`max_abs` 34–70），旧 “rocBLAS EXACT” 计时臂也误用了 `rocblas_gemm_algo_standard`，忽略了 solution index。15 个 Shape 的 rocBLAS 全解重赛、正确 NN、Fused QKV 与完整 DiT 复验均因 GPU compute queue 锁死而未能执行，因此本轮是**部分完成 + 明确阻塞**，不是完整的“无收益”结论。

---

## 0. 本轮实际完成与未完成

| 项目 | 状态 | 说明 |
|---|---|---|
| LT00 源码/运行时审计 | **PASS** | 负 index = Tensile，正 index = hipBLASLt；gfx1100 默认 Tensor；库 hash 已锁定 |
| LT01 15-shape 真实 Shape 清单 | **PASS** | 15 个核心 + 3 个 16384 扩展 Shape |
| LT01 旧 Q30 TN 数值筛查 | **RETROSPECTIVE_PASS_NEGATIVE** | 3,200 个 candidate entry，1,391 次实际执行，0 个 raw-byte EXACT；但基线臂不完整 |
| LT01 修正后 GPU 枚举/比较 | **BLOCKED** | GPU queue wedge；`cross_library.cpp` 已修正并加 preflight |
| LT02 Fair cross-library A/B | **BLOCKED** | 未得到受控同环境计时 |
| LT03 TN/NN Layout | **NN 结果撤回** | 旧 NN descriptor 错误；修正版 CPU oracle 通过，GPU 未跑 |
| LT04 BF16 Fused QKV | **BLOCKED** | 源码/CPU 代数/Packing 成本完成；GPU 数值与性能未跑 |
| LT05 Epilogue | **NO_OPPORTUNITY** | 265 个权重 tensor 全部无 bias |
| LT06 Workspace/24GB | **ANALYTICAL_ONLY** | 权重 13.253 GiB、QKV 3.0 GiB、MLP 9.0 GiB；无新候选 workspace |
| LT07 Full DiT | **NOT_RUN** | 没有通过 EXACT 的新候选 |
| LT08 RCA/上游 | **SOURCE_PASS_PHYSICAL_DEFERRED** | 无 Profiler；无新版本物理对比 |
| LT09 跨库表 | **NO_CHANGE** | 保留 QIR2.1 EXACT；客户仍无需 Autotune |

---

## A. Backend Competition Summary

下表 Stock / EXACT 列是 **QIR2.0 / QIR2.1 历史受控微基准收据**，不是本轮 Q30 重新测量；Q30 新臂为 `BLOCKED`。不得把历史 Stock 慢值用来夸大 Q30 收益。

| GEMM Shape (M×N×K) | Stock ms | QIR2.1 EXACT Tensile ms | hipBLASLt TN（旧筛查） | hipBLASLt NN | Winner | EXACT |
|---|---:|---:|---|---|---|---|
| 4096×4096×4096 | 2.6548 | 1.8356 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 4096×24576×4096 | 13.7344 | 11.4648 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 4096×4096×12288 | 8.4125 | 5.9923 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 6912×4096×4096 | 4.1906 | 3.0810 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 6912×24576×4096 | 24.6013 | 20.4495 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 6912×4096×12288 | 14.0552 | 10.3260 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 8160×4096×4096 | 4.9872 | 3.6733 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 8160×24576×4096 | 29.4565 | 24.1522 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 8160×4096×12288 | 16.2541 | 12.3704 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 12288×4096×4096 | 7.1835 | 5.5189 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 12288×24576×4096 | 44.2470 | 36.3851 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 12288×4096×12288 | 24.7544 | 20.2601 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 16512×4096×4096 | 9.6220 | 7.4746 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 16512×24576×4096 | 60.0979 | 49.1085 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |
| 16512×4096×12288 | 32.3261 | 27.3123 | 0 EXACT（≤128） | 撤回 | QIR2.1 Tensile | QIR2.1 PASS；Q30 NOT_RUN |

完整机器可读版本：`CROSS_LIBRARY_GEMM_SCOREBOARD.csv`（18 行，含 3 个扩展 Shape，扩展 Shape 不计入 15 分母）。

**关键声明：**

- 旧 Q30 的 `0 EXACT` 只对 **direct hipBLASLt TN** 成立，且是 retrospective；它没有枚举 rocBLAS 的 negative/positive solution space。
- 旧 Q30 的 NN 数字全部撤回；见 `Q30_RETRACTION_NOTICE.md`。
- Q30 没有产生任何 `CROSS_LIBRARY_EXACT_OPTIMIZATION_ADMITTED` 或 `HIPBLASLT_EXACT_LAYOUT_OPTIMIZATION_ADMITTED`。

---

## B. Algorithm Search Coverage

| 覆盖对象 | 实际范围 | 结果 |
|---|---|---|
| QIR2.0 EXACT 选型 | 6 个代表 Shape × 160 个 rocBLAS candidate | 每 Shape 74 个 EXACT survivor；见 `EXACT_SOLUTION_PROVENANCE_MATRIX.csv` |
| QIR2.0 未覆盖 Shape | 9/15 个交付 Shape | **无 per-shape candidate enumeration**，只有后续 15-shape microbench |
| Q30 旧 direct hipBLASLt TN | 15 核心 + 3 扩展 × 最多 128 个去重 algorithm | 3,200 个 entry、1,391 次执行；0 raw-byte EXACT；max_abs 0.015625–1.0（随输出量级，约 1 BF16 ulp 级） |
| Q30 旧 NN | 3 个 Shape | **INVALID**：`opB=T`，max_abs 34.19–70.0 |
| Q30 修正版 harness | 已编译、已加 `--preflight`、30/30 TN+NN Shape preflight PASS、CPU oracle 通过 | **GPU 未执行**：queue wedge |
| Workspace 0/32/128/256/512 MiB | 旧 TN 筛查在 M=4096,N=24576 上全部 0 EXACT | 不能证明全 workspace space |
| 枚举完整性 | `ALL_COMPATIBLE_PLUS_HEURISTIC_CAPPED_128` | **不是 Exhaustive**；不宣称穷举 |

**Provenance 重大发现（本轮新增）：**

1. QIR2.1 的 `qualified_shapes.json` 指向 `evidence/GEMM_SELECTION_W7900.jsonl`，该文件只存在于 QIR2.0 交付包，且只有 6 个代表 Shape（不是 15 个）。
2. 6 个有枚举证据的 Shape 中，有 3 个交付 ID 与同 ledger 内最快 EXACT 不同：
   - `4096³`：ledger 最快 `-1140856063` 1.9418 ms；交付 `-1140856068`（ledger 内 1.9780 ms，后续 microbench 1.8356 ms）。
   - `24576×4096×4096`：ledger 最快 `-1140856068` 12.2251 ms；交付 `-1140856061`（ledger 内 12.2895 ms，后续 11.4648 ms）。
   - `24576×16512×4096`：ledger 最快 `-1140856063` 49.7056 ms；交付 `-1140856061`（ledger 内 49.7200 ms，后续 49.1085 ms）。
3. 这些差异多在 3% 以内，且跨 run 重排；本轮无法用 fresh controlled A/B 判断是噪声、clock state 还是真实 kernel 差异。**不能宣称交付 ID 是全部合法候选中最快。**

证据：`EXACT_SOLUTION_PROVENANCE_MATRIX.csv`、`PROVENANCE_RCA.md`、`PROVENANCE_RECEIPT.json`（含 SHA256）。

---

## C. Weight Layout Results

### C.1 正确布局语义（CPU oracle 已证）

模型数学是 `Y = X W^T`。库的 TN/NN 是 **descriptor**，不是数学公式的转置：

- **TN（模型的原始布局）**：A buffer = `W(N,K)` row-major → col-major `K×N`，`opA=T`，`lda=K`；B buffer = `X(M,K)` row-major → col-major `K×M`，`opB=N`，`ldb=K`；D = col-major `N×M`，`ldc=N`；D 的 bytes 就是 row-major `Y(M,N)`。
- **NN（预转置 W'）**：`W' = W^T`，`(K,N)` row-major → col-major `N×K`，`opA=N`，`lda=N`；B 仍是 `X(M,K)` row-major → col-major `K×M`，`opB=N`，`ldb=K`；`ldc=N`。
- 两者在 FP64 CPU reference 上 `max_rel_err = 0`；`layout_oracle.py` 的 `LT_LAYOUT_ORACLE.json` 是可复现 receipt。

### C.2 旧 NN 为什么错

旧 harness 用 `matA(N,K)`、`matB(K,M)`、`opB=T`。这会把 `W(N,K)` 与 `X(M,K)` 相乘：

- `M != K`：inner dimension 不匹配，descriptor 无效；
- `M == K`：也只会算 `W·X`，不是 `W·X^T`。

旧数据 `max_abs` 34.19–70.0，而正确 TN 是 0.0625–1.0，量级完全不同。**旧 `NN_FASTER_BUT_NOT_BITWISE` 和 `1.569×` 均撤回。**

### C.3 为什么 TN 旧筛查 0 EXACT

旧 TN 的 C++ stock 调用在每个 Shape 都与 Python reference bitwise 相等，TN descriptor 正确；所有 hipBLASLt TN candidate 的 `max_abs` 只有约 1 个 BF16 ulp，但 raw bytes 不同。这是**归约顺序差异**，不是布局错误，也不是库 Bug。是否有一个候选能在合法 reduction order 下 bitwise 相等，本轮修正版没有跑完，不能下最终结论。

### C.4 预转换成本 / 24GB

| 项目 | Bytes | GiB |
|---|---:|---:|
| BF16 DiT 全模型 | 14,230,249,472 | 13.253 |
| VAE BF16 | 675,480,808 | 0.629 |
| QKV 权重（32 blocks × 3 × 32 MiB） | 3,221,225,472 | 3.000 |
| MLP gate_up + down（32 blocks） | 9,663,676,416 | 9.000 |
| 单 block 权重 | 436,207,616 | 0.4063 |
| QKV fused duplicate（若同时保留原权重） | +3,221,225,472 | **+3.000** |
| 全 MLP duplicate（若同时保留） | +9,663,676,416 | **+9.000** |

- 预转置/Concat 本身是 BF16 bit copy，不改每个元素的 bit pattern（`qkv_fusion_oracle.py` 的 SHA256 三段相等）。
- **Break-even Invocation Count = 一次性布局成本 / 每次 GEMM 节省**。由于没有合法 NN/融合候选的有效 GPU 计时，本轮**无法计算**这一数字。
- 24GB XTX：QIR2.1 实测 1024²/24 采样峰值 19.783 GiB（`BF16_MEMORY_PARETO_FRONTIER.csv`）；若额外 duplicate 3 GiB QKV，约 22.8 GiB，余量很窄；MLP duplicate +9 GiB 不可行。必须使用 replace/lazy/CPU canonical；**不得删除唯一可恢复的原始权重**。
- XTX 未实机验证，不能用 W7900 48GB 状态替代 24GB 物理准入。

---

## D. BF16 Fused QKV

### D.1 源码审计

`ComfyUI/comfy/ldm/qwen_image21/model.py`：

- `Attention` 中 `to_q`、`to_k`、`to_v` 均为 `Linear(dim, inner_dim, bias=False)`；三者输入相同，无 bias；32 个 Transformer block。
- 形状：每次 `4096×4096`（N×K）；融合后 `N=12288, K=4096`。
- `to_out` 也是 `bias=False`。
- MLP 已经是 `gate_up` 融合（N=24576），并由 `linear_input_act(..., "swiglu")` 把 SwiGLU 融到 down projection；这不是 QKV 融合。

### D.2 CPU 代数结果

`BF16_FUSED_QKV_CPU_ORACLE.json`：

- `W_qkv = concat(Wq,Wk,Wv)` 的三段 SHA256 与原始三段分别相等 → **权重 bit 不变**。
- 在 CPU BF16 输入、FP32 累加、单次 BF16 rounding 的参考实现中，separate 3 GEMM 与 fused 单 GEMM 的 Q/K/V 逐元素 bitwise 相等（因为每个输出列的 K 归约顺序相同）。
- 错误 split 会被检测到。
- **这不能代替 GPU exact 验收**：N=12288 可能选择不同 tile/reduction order。

### D.3 性能与安全

| 项目 | 结果 |
|---|---|
| 三次 QKV EXACT GEMM（QIR2.1） | 4096 tokens 时约 3×1.8356 = 5.51 ms（历史微基准） |
| Fused N=12288 | **NOT_RUN_GPU_BLOCKED** |
| Weight Concat（每 block 96 MiB） | CPU bit copy；无 GPU 计时 |
| Output Split / `.contiguous()` | **NOT_MEASURED**；不能只报告 launch 3→1 |
| 额外显存 | +3.0 GiB（32 blocks，若 duplicate） |
| 原始权重可恢复性 | 未建立 fused lifecycle；因此仅 Research-only |
| 结论 | `NOT_RUN_GPU_BLOCKED`；不进入产品候选 |

---

## E. Epilogue

`EPILOGUE_OPPORTUNITY_AUDIT.json`：

- 265 个 DiT BF16 tensor 中 **0 个 `.bias`**；
- `qwen_image21/model.py` 的 14 个 `Linear(..., bias=False)`，0 个 `bias=True`；3 个未显式写 bias 的 Linear 属于 FunControl/editing 分支，不在基础 DiT 路径；
- 因此基础 DiT 没有真实的 `GEMM + Bias` 可融合机会；
- 唯一的后处理融合 `linear_input_act` 是 SwiGLU，不是 hipBLASLt 的 GEMM+Bias epilogue。

**结论：`NO_OPPORTUNITY`。** 没有做无模型价值的 rounding-boundary 实验；也没有宣称任何 epilogue 收益。

---

## F. Full-model Performance

由于没有任何 Q30 候选通过微基准 EXACT 门禁，**没有执行 Q30 的完整 DiT A/B/C/D**。下表 QIR2.1 参考值为既有交付，Q30 候选均为 NOT_RUN；不得把历史微基准收益冒充完整 DiT 收益。

| Resolution | Steps | QIR2.1 | Q30 Candidate | Incremental Reduction | Quality |
|---|---:|---:|---|---:|---|
| 1024×1024 | 24 | 32.94 s（QIR2.1 D） | NOT_RUN | NOT_ESTABLISHED | NOT_RUN |
| 1024×1024 | 40 | 53.36 s（QIR2.1 D） | NOT_RUN | NOT_ESTABLISHED | NOT_RUN |
| 1536×2048 | 24 | 159.80 s（QIR2.1 D） | NOT_RUN | NOT_ESTABLISHED | NOT_RUN |
| 1920×1088 | 24 | 86.14 s（QIR2.1 D） | NOT_RUN | NOT_ESTABLISHED | NOT_RUN |
| 2048×1536 | 24 | 161.86 s（QIR2.1 D） | NOT_RUN | NOT_ESTABLISHED | NOT_RUN |
| 2048×2048 | 24 | 273.78 s（QIR2.1 D，factorial caveat） | NOT_RUN | NOT_ESTABLISHED | NOT_RUN |
| 2752×1536 | 24 | 265.91 s（QIR2.1 D） | NOT_RUN | NOT_ESTABLISHED | NOT_RUN |

机器可读：`LT_FULL_DIT_PERFORMANCE_SCOREBOARD.csv`。

---

## G. GPU Kernel RCA

### G.1 实际 Backend

`ROCm/rocm-libraries` tag `rocm-7.2.4` 源码：

- `tensile_host.hpp`：`solution_index < -10` → Tensile；`solution_index > 0` → hipBLASLt（one-based）；0/-1 → default。
- `handle.hpp`：`isDefaultHipBLASLtArch()` 仅 gfx1200/1201/950；**gfx1100 默认不是 hipBLASLt**。
- QIR2.1 的 `Gemm_Rocblas_-1140856068/-1140856061` 是 **Tensile**，不是 hipBLASLt。
- QIR2.1 实际 dispatch：3-step 1024² 运行 577 次 `ResultEntry found`，444 次 unknown-shape default；Guard/Runtime 不变。

### G.2 TN hipBLASLt Candidate

旧 TN 枚举的 kernel 名（示例）：`Cijk_Alik_Bljk_BBS_BH_Bias_AuxB_HA_S_SAV_UserArgs_MT128x48x32_...`、`MT160x32x32`、`MT16x64x32`；全部 `ISA1100`、`MI16x16x1`。它们与 Tensile 的归约顺序不同，输出差约 1 个 BF16 ulp，因此 0 raw-byte EXACT。

### G.3 未能建立的部分

- 没有 Profiler（ `rocprof` 未运行）→ Wave/Tile/occupancy/LDS/VGPR 等微架构根因 `NOT_ESTABLISHED`。
- 没有 fresh hipBLASLt TN 计时（旧 harness 只计时了 EXACT survivor，而 survivor=0）→ 不能回答 “hipBLASLt TN 为什么快/慢”。
- 没有正确 NN 计时 → 不能回答 “NN 是否更快”。
- 不能凭 `max_abs` 差异反推具体硬件根因；只能确认 reduction order 不同。

### G.4 本轮真正的 RCA：GPU Queue Wedge

这是我们 harness 的 OOB 写入（`ldc=n`）导致的 compute queue 锁死，不是 ROCm 库缺陷。完整时间线、证据和 recovery runbook 见 `LT_GPU_WEDGE_RCA.md`。这一事件直接导致 Q30 物理实验 `BLOCKED_DEPENDENCY`。

---

## H. Product Value

- **不更新** QIR2.1 EXACT Solution Table；不修改运行时默认 Backend。
- 客户仍**无需 Autotune**、无需选择 rocBLAS/hipBLASLt、无需手动转换权重。
- 没有新增 Weight Layout Adapter、Fused QKV 或 Epilogue 集成，因此没有增加产品复杂度。
- 保持 QIR2.1 的 Runtime Guard、专用 Worker、未知 Shape 回退、事务回滚。
- RX 7900 XTX 24GB 仍需独立实机验核；本轮没有把 W7900 结果推广为 XTX 准入。
- 由于 GPU blocker，Q30 没有产生可交付的性能优化；保留 QIR2.1 的产品路径是正确选择。

---

## I. AMD ROCm Upstream Value

可复现材料：

- `bench/qir_kernel_21/q30/cross_library.cpp`（修正版，含 preflight）；
- `layout_oracle.py`、`qkv_fusion_oracle.py`、`model_memory.py`；
- `RETROSPECTIVE_Q30_TN.csv`（15+3 Shape，3,200 个 candidate entry / 1,391 次执行，0 EXACT）；
- `CROSS_LIBRARY_GEMM_SCOREBOARD.csv`、`EXACT_SOLUTION_PROVENANCE_MATRIX.csv`。

已复现的问题（不是 Bug）：

1. gfx1100 BF16 TN 的 direct hipBLASLt 候选与 rocBLAS/Tensile stock 的 BF16 输出存在 1 ulp 级差异；对“要求 raw-byte 替换”的 workload，这是一个真实的选择缺口。
2. gfx1100 默认不走 hipBLASLt；positive solution index 需要 `ROCBLAS_USE_HIPBLASLT=1` 或显式路径，跨库自动化必须按实际 descriptor 分发。
3. 同一真实 Shape 的候选排名在跨 run 之间会出现 <3% 的重排；需要固定 clock/ABBA/独立进程复验，不能单次最快值选型。

研究假设（未证实，不得当 Bug）：

- 某些 TN/NN tile 可能同时满足相同 reduction order 和更高吞吐；需要 fresh GPU 扫描。
- 没有足够证据声称 AMD 上游存在可提交的性能回归或正确性 Bug；本轮未向第三方提交 Issue/PR。

---

## J. GitHub Delivery

本轮新增/修正的交付文件：

- `reports/qir-kernel-2.1/q30-hipblaslt/FINAL_REPORT_ZH.md`（本文件）
- `reports/qir-kernel-2.1/q30-hipblaslt/EXECUTIVE_SUMMARY_EN.md`
- `reports/qir-kernel-2.1/q30-hipblaslt/FINAL_VERDICT.json`
- `reports/qir-kernel-2.1/q30-hipblaslt/Q30_RETRACTION_NOTICE.md`
- `reports/qir-kernel-2.1/q30-hipblaslt/LT_GPU_WEDGE_RCA.md`
- `reports/qir-kernel-2.1/q30-hipblaslt/EXACT_SOLUTION_PROVENANCE_MATRIX.csv`
- `reports/qir-kernel-2.1/q30-hipblaslt/PROVENANCE_RCA.md`
- `reports/qir-kernel-2.1/q30-hipblaslt/CROSS_LIBRARY_GEMM_SCOREBOARD.csv`
- `reports/qir-kernel-2.1/q30-hipblaslt/ALGORITHM_SEARCH_COVERAGE.csv`
- `reports/qir-kernel-2.1/q30-hipblaslt/LT_WORKSPACE_PARETO.csv`
- `reports/qir-kernel-2.1/q30-hipblaslt/LT_FULL_DIT_PERFORMANCE_SCOREBOARD.csv`
- `reports/qir-kernel-2.1/q30-hipblaslt/LT24GB_TARGET_FEASIBILITY.md`
- `reports/qir-kernel-2.1/q30-hipblaslt/UPSTREAM_CONTRIBUTION_CANDIDATES.md`（更新）
- `bench/qir_kernel_21/q30/cross_library.cpp`
- `bench/qir_kernel_21/q30/layout_oracle.py`
- `bench/qir_kernel_21/q30/qkv_fusion_oracle.py`
- `bench/qir_kernel_21/q30/model_memory.py`
- `bench/qir_kernel_21/q30/build_provenance.py`
- `bench/qir_kernel_21/q30/build_scoreboards.py`
- `bench/qir_kernel_21/q30/retrospective.py`
- `bench/results/qir-kernel-2.1/q30-hipblaslt/*`（receipts）

原始第一轮 Q30 数据保留并标注为 superseded；见 `Q30_RETRACTION_NOTICE.md`。

**Research PR:** https://github.com/AIwork4me/qwen-image-rocm/pull/17
**Branch:** `mission/qir-kernel-2.1-q30-corrected`
**Commit:** `b7d093d`

---

## K. 结论与下一步

**本轮结论：**

- 没有发现经本轮受控实测、比 QIR2.1 EXACT Tensile 更快且 raw-byte 一致的 hipBLASLt 实现；
- 旧 Q30 NN “更快”结论已撤回；
- QIR2.1 交付表保持 15 行，但 provenance 存在 9 个 Shape 缺口和 3 个排序不一致，必须在未来 GPU 恢复后补齐；
- 当前 GPU compute queue 被我们早期 harness 的 OOB 写死，Q30 物理实验 `BLOCKED_DEPENDENCY`，需要 host-level reset 或 pod reschedule。

**恢复后的最小重跑顺序：**

1. `cross_library --preflight`（TN/NN）→ `--layout-check`；
2. 15 个核心 Shape 的 rocBLAS `get_solutions` 全解 × stock raw-byte 比较（不只看 hipBLASLt）；
3. 正确的 direct hipBLASLt TN/NN × 0/32/128/256/512 MiB workspace；
4. 对 EXACT survivor 做 10 warmup + 30 timed ABBA，并与 QIR2.1 同进程/独立进程复验；
5. Fused QKV 与 epilogue（epilogue 已判定无机会）；
6. 只有通过微基准 EXACT 且 ≥3% 的候选才进入完整 DiT；完整 DiT 需 ≥2% 且 trajectory/VAE/pixel EXACT；
7. 更新 LT09 跨库表；否则保留 QIR2.1 并记录负结果。

**不得**在 GPU 未恢复、NN 未重测、9 个 Shape 未枚举的情况下宣称 Q30 完成或 hipBLASLt 全面失败。


---

## 附录：QIR-CLOSURE-2.2 证据纠错补充（2026-12-09）

- 全部历史原始数据与旧报告保留，撤回项见 `Q30_RETRACTION_NOTICE.md`。
- 修正版 `cross_library.cpp` 已改为强制 Preflight、统一 Descriptor、Checked Size
  Accounting、fail-closed Comparator，并修复 hipBLASLt Repeatability 的 Buffer 绑定。
- 本轮真实 GPU 自检结果：
  - L1 CPU descriptor / mutation tests：PASS；
  - L2 小尺寸合法 TN `128x256x64`：PASS（stock/ref 与重复性 bitwise）；
  - L2 小尺寸合法 NN `128x256x64`：PASS；
  - `--layout-check` `17x13x11`：PASS；
  - 4096³ 诊断性 smoke：harness 可执行，但 ad-hoc `torch.mm` 参考与 C++ stock
    rocBLAS default 不 bitwise（39929/16777216 elements，max_abs 0.5）。因此
    **不能**把该 smoke 记为 L3 物理资格；真实 Shape 的 Stock Reference Identity
    必须在 QIR-GPU-REQUAL-1.0 中先建立。
- Q30 的正确状态是 `PARTIAL_WITH_DECLARED_LIMITATIONS`，不是完整负结果，
  也不是完整 GPU 资格。
