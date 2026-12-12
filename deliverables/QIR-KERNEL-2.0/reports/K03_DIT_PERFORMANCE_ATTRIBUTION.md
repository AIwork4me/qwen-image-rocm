# K03 — DiT Performance Attribution

日期：2026-12-11（Asia/Shanghai）
方法：`RADIANCE_AQL_TRACE` 单请求边界 census（时钟域对齐 REALTIME↔MONOTONIC）+ 引擎阶段墙钟 + 模型结构 FLOP 数学 + K06 microbenchmark 交叉验证。

## 1. Dispatch 结构（每张图，25 steps）

**四分辨率下 dispatch 完全相同：10,590 次 / 41 个 kernel**（1024² 与 2048² 的 kernel 直方图与网格逐项一致）。

| Kernel（去修饰名） | 次数/图 | 占比 | 角色 |
|---|---:|---:|---|
| r3dh_gemm_i8a8_tiled | 3,200 | 30.2% | INT8 W8A8 GEMM 主力（WMMA iu8） |
| ln_mod_quant | 1,638 | 15.5% | AdaLN 层归一化+调制+量化（融合） |
| had_quant_wave_i8g ×2 变体 | 1,808 | 17.1% | Hadamard 旋转+门控量化（FFN 路径） |
| qk_norm_rope_any | 868 | 8.2% | QK 归一化 + RoPE（融合） |
| quant_act_i8g | 800 | 7.6% | 激活量化（attention 出口） |
| halo_attn_ps ×2 变体 | 836 | 7.9% | prefix-self attention |
| aql_copy1 + aql_copy_link | 463 | 4.4% | copy kernel（无 SDMA 通道的替代） |
| r3dh_gemm_i8a8（unchained） | 272 | 2.6% | 小 M 段 W8A8 GEMM |
| 其余（gemv/rmsnorm/binary/unary/timestep/flow_euler/conv/l2norm/randn 等） | ~25 | 0.2% | 杂项 + VAE + 采样器 |

- 每步（25 steps）≈ 424 次 dispatch；36 层 DiT 每层每步约 11–12 次 dispatch。
- GEMM 网格在 1024²/2048² **完全一致**（(8192,32)/(24576,32)/(49152,32)/(8192,128)/(24576,128)/(49152,128)，WG=256）→ M/N 循环在 kernel 内部（persistent 风格），分辨率扩容不增加 launch 数。
- 冷请求（首图）额外有模型加载段 copy 洪峰（aql_copy_link 在请求前 startup 段 1,555 次）。

## 2. Host 提交 vs GPU 执行

- 小间隙（<50ms 的 inter-dispatch host 空隙）合计：1024² 96.9 ms / 23.4 s = **0.41%**；2048² 79.5 ms / 135.2 s = **0.06%**。
- 结论：**host 提交管道饱和，引擎是 GPU 执行受限（execution-bound），不是 launch-rate 受限**（尽管 WSL kernarg 走 pinned host 跨链路，host 仍完全跟得上）。
- 每请求平均 dispatch 节奏：1024² 2.21 ms/dispatch；2048² 12.77 ms/dispatch（同一 dispatch 结构，执行时间 ×5.8）。

## 3. FLOP 归因（结构：36 层，d=4096，QKV 6144，FFN 12288，GQA 32/8 头）

| 项 | 1024²（M=4,320） | 2048²（M=16,608） |
|---|---:|---:|
| GEMM FLOP / 图（25 步） | 1.50 PFLOP | 5.77 PFLOP |
| Attention FLOP / 图 | 0.28 PFLOP | 4.07 PFLOP |
| 合计 | 1.78 PFLOP | 9.84 PFLOP |
| denoise 实测 | 23.36 s | 135.90 s |
| **有效吞吐（全部时间记为数学）** | **76.2 TOPS** | **72.4 TOPS** |
| int8 WMMA 理论峰值（94.4 TFLOPS bf16 ×2） | ~188 TOPS | ~188 TOPS |
| 峰值利用率上界 | 40.5% | 38.5% |

**归因结论**：
1. 两分辨率有效吞吐几乎一致（76 vs 72 TOPS）→ 引擎扩展干净，无分辨率特有的低效。
2. 2048² 慢的根源是**模型固有复杂度**：tokens ×3.85 使 GEMM FLOP ×3.85，attention 二次项 ×14.9（attention 占 FLOP 从 16% 升至 41%）。
3. 扣除非 GEMM kernel（norms/quant/rope/attention softmax/copy ≈ 10,590−3,472 次 dispatch）后，GEMM kernel 本体效率估计 60–70% 峰值（无 per-kernel GPU 计时，为推断值，标注 INFERRED）。

## 4. 无法测量的指标（诚实清单）

| 指标 | 状态 | 原因 |
|---|---|---|
| per-kernel GPU 执行时间 | **UNAVAILABLE** | WSL2 无 rocprof 前端（仅 roctracer 库、无 ROCt AQL activity 支持）；AQL trace 只有 host 提交时间戳 |
| GPU 时钟/温度/功耗 | UNAVAILABLE | rocm-smi 不可用（无 amdgpu 内核模块） |
| SDMA copy 通道时间 | N/A | WSL2 无 SDMA，copy 走 copy kernel（已计入 census） |

替代证据链：阶段墙钟（COND/DENOISE/DECODE）+ dispatch census + K06 microbenchmark（独立 W8A8/rotation/quant kernel 计时）+ FLOP 数学四路交叉。

## 5. 对 K07/K08 优化的指向

1. **非 GEMM kernel 占 dispatch 数 67%、估计占时间 30–40%**（ln_mod_quant/had_quant/qk_norm_rope/quant_act 四类融合 kernel）→ 融合空间已较满（上游已做 ln+mod+quant、qk+norm+rope、had+quant+gate 融合），进一步融合需改变 kernel 边界，风险高。
2. **launch-rate 不是瓶颈**（§2）→ Runtime 侧 AQL/kernarg 微优化收益上限低。
3. **Resizable BAR 未开启**（引擎启动警告：kernarg 走 pinned host）— 对本负载影响被 §2 证明为非主导，但在 native Linux + ReBAR 上 launch 余量会更大。记为产品建议而非本轮优化项。
4. **2048² 的 attention FLOP 占 41%** → 高分辨率专项（K08）的最有价值方向是 attention kernel 本身（已在 halo_attn_ps 内，RDNA3 tuned）或序列处理结构性变化（超出品质保持范围）。

证据：`~/qir/k20/evidence/K03/aql_trace.csv`（33,131 行）、`census_*.json`、`request_markers.txt`。
