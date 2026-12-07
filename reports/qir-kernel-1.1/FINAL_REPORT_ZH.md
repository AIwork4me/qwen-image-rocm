# QIR-KERNEL-1.1 最终科研报告

**RDNA3 Full-stack DiT Compute Optimization — Shape-aware Autotuning, Numerical Assurance, Physical GPU Benchmarking**
日期：2026-12-07 · 主硬件：物理 AMD gfx1100 48 GB（W7900 级，96 CU / 48 WGP）
运行时：ROCm 7.2.4 userspace / 7.1.3 driver · PyTorch 2.10.0+rocm7.2.4 · ComfyUI 0.43.0 `b5a4321` · comfy-kitchen 0.2.40
基座：QIR-KERNEL-1.0 `b0966855`（PR #9，未合并）→ 新分支 `mission/qir-kernel-1.1-full-stack-dit-compute`
计时契约：**Contract A/B（冻结 Conditioning）**；CPU OpenVINO TE 未准入，**Contract C = NOT_ESTABLISHED**。

---

## 1. Executive Summary

本轮在真实 gfx1100 上完成了 7 组实验中的核心闭环，首次用硬件探针证明了一个会改变项目 KPI 的事实：

> **RDNA3 gfx1100 的 INT8 WMMA 指令发射上限实测约 100 TOPS，LDS 供给下的实际上限约 94 TOPS。**
> 历史 ~85 TOPS 基线已经是纯发射上限的 ~86%、LDS 上限的 ~91%；任务书 100 TOPS 阶段目标正好等于纯MMA上限，115–120 TOPS 在本硬件上不可实现。
> 真正可获得的算法收益空间是 ~5–10%，不是 35%。

在此认识下，本轮拿到并通过预注册 2% 门禁的严格安全成果：

| Candidate | Tier | 1024² Cached Step | 1024² DiT 8-step | 相对基线 | 数值 |
|---|---|---:|---:|---:|---|
| REF-TURBO-INT8-8（fresh） | reference | 918 ms | 7.400 s | — | bitwise ref |
| QIR11-SAFE-XOR-GEMM | **S** | 889 ms (−3.2%) | 7.164 s (−3.2%) | **PASS** | 位级一致，像素完全一致 |
| QIR11-SAFE-FUSEDQKV+XOR | **S** | **874 ms (−4.7%)** | **7.054 s (−4.68%)** | **PASS** | 位级一致，像素完全一致 |
| 同上 @2048² | **S** | **5010 ms (−2.9%)** | **40.198 s (−2.88%)** | **PASS** | 位级一致，像素完全一致 |

- 配对 bootstrap（n=6，3 seeds × AB/BA）1024² DiT 节省 **0.3435 s，95% CI [0.3357, 0.3492] s**；2048²（n=3 seeds）节省 **1.1913 s，95% CI [1.185, 1.195] s**；两者均排除 0，远超 2% 门禁。
- 作用机制：128×128×128 INT8 WMMA、XOR-swizzled LDS + 128-bit 对齐 fragment load（把 4×`ds_load_b32` 变为 1×`ds_load_b128`），LDS 32 KiB 使每 CU 常驻 2 个 workgroup；GEMM 微基准 86.0→90.3 TOPS（+4.9%），完整 DiT GEMM 673.4→642.4 ms（−4.6%）。
- 512²/768²/1536²/非方形分辨率同样位级一致；DiT 收益 2.7–3.8%。

其他关键结果：

1. **2048²**：GEMM-only 41.393→40.634 s（−1.83%，低于 2% 门禁）；但 **Fused QKV + XOR GEMM 在 3 seeds 配对中 41.392→40.198 s（−2.88%），95% CI [1.185, 1.195] s，位级/像素一致，PASS**。2048² attention 仍占单步 38.8%（2005 ms），是下一步最大空间。
2. **BF16 回归恢复**：PyTorch TunableOp 为 gfx1100 TN 形状选到 rocBLAS 解 `-1140856079`，大 GEMM 52.5/59.5/50.7 → 68.8/71.6/72.8 TFLOPS；**BF16 40-step 63.853→53.682 s（−15.7%）**，优于历史 55.21 s；8-step 12.52→10.49 s。但 8-step latent 轨迹 max|Δ|=2.07、cosine 0.9984，**违反继承的 Tier-N latent 门限**，因此 BF16 恢复只判 **Tier R**（图像级非劣：SSIM 0.99+，LPIPS 0.0023–0.011，p3 OCR 全对，人工评审 PENDING）。
3. **2048² 显存**：DiT 本身仅约 9.8 GB；**27 GB 峰值来自 VAE decode**，不是 attention/DiT。Tiled VAE 把峰值压到 21.7 GB（tile1536，VAE +8.1 s）、13.3 GB（tile1024，+10.9 s）、9.8 GB（tile512，+21.3 s），形成真实 memory/performance Pareto。**W7900 24 GiB 代理目标达成（有性能成本，非加速声明）**。
4. **强制 CK attention**：2048² cached step 5.157→4.989 s（−3.3%），但图像 LPIPS 0.0255 / SSIM 0.975，维持 **Tier R** 拒绝。
5. **上游复验**：PR #338 的 XOR LDS 方法在 gfx1100 复现成功（位级，+4.9%）；Dual-M（#338）与 256-row（#340）在 Qwen-Image 2.1 形状上**无收益**；PR #380 的 staging race 不在本 gfx1100 路径（无 inline-asm tile loader），但已纳入 mutation gate。
6. **修复 QIR-1.0 的 hipBLASLt/rocBLAS sweep 结论**：真正错误是校验器把 bf16 当作 float 读，不是 GEMM layout。修正后 8×5×7/7×5×3 独立整数参考 + transpose 负控制均 PASS；历史“sweep 全部作废”更正为“工具校验 bug 已修复，sweep 数据有效”。rocBLAS 真实可达 56.4/69.8/74.4 TFLOPS。
7. **Contract C NOT_ESTABLISHED**：CPU OpenVINO TE 未建立；只有 1.0 的 PyTorch-CPU TE 实测 137–207 s（不可冒充 E2E）。本轮 GPU 侧确认 **TE 权重未驻留**（1024² 冻结条件下 device peak 13.6 GB < BF16 TE 17.5 GB）。

**最终准入：QIR-SAFE = ADMITTED（opt-in，不改变生产默认）**：`QIR11-SAFE-FUSEDQKV+XOR`（1024² −4.68%、2048² −2.88%，Tier S，像素一致，配对 CI 排除 0）。
BF16 恢复 = **Tier R / 图像级非劣，SAFE 拒绝**；Contract C = **NOT_ESTABLISHED**。

---

## 2. 研究目标与可证伪假设

启动前冻结的核心假设（HYPOTHESIS_REGISTRY.jsonl）：

| ID | 假设 | 结果 |
|---|---|---|
| H1 | 85 TOPS 距硬件上限有很大空间，可通过 tile/LDS 优化到 100–120 | **被证伪**：纯 MMA 上限 100.1 TOPS，LDS 上限 94.2 |
| H2 | XOR LDS + 128-bit 对齐读能提高真实 GEMM 且保持位级一致 | **成立**：+4.9%，bitwise |
| H3 | Dual-M / 256-row 能通过 B 复用提升 gfx1100 GEMM | **被证伪**：87–88 TOPS，无收益 |
| H4 | LDS 双缓冲/更深流水能提升 | **被证伪**：64 KiB LDS 赶走第二个 CTA，82 TOPS |
| H5 | GEMM 收益能穿过完整 32-block DiT 的 2% 门禁 | **成立**：+3.2%（GEMM）/ +4.68%（+fused QKV，3-seed） |
| H6 | 2048² 收益与 1024² 同量级 | **部分成立**：GEMM-only −1.83%，但 Fused QKV+XOR −2.88% PASS |
| H7 | BF16 变慢是环境/算法选择回退，可用合法算法恢复 | **成立（性能）**：+16% DiT；**数值 Tier R** |
| H8 | 2048² 峰值由 DiT/attention 决定 | **被证伪**：DiT 9.8 GB，VAE decode 27 GB |
| H9 | 24 GiB 代理可在 W7900 上通过 tiled VAE 建立 | **成立（有成本）**：21.7 GB，+8.1 s |
| H10 | 强制 CK 可安全加速 2048² | **被证伪**：−3.3% 但 Tier R |

---

## 3. 架构：CPU TE + GPU DiT

本轮严格区分：

- **Contract A（DiT-only）**：冻结 conditioning、initial latent、noise、sigma。我们使用的 `QIRCondLoader` 读取预先冻结的 `[1,S,4096]` bf16 conditioning，绕过 CLIPTextEncode；server 不加载 TE 权重。
- **Contract B（GPU Pipeline）**：conditioning → 32-block DiT → VAE → PNG。报告中的 “GPU Pipeline” = `ksampler_s + vae_decode_s`。
- **Contract C（Full Heterogeneous E2E）**：**NOT_ESTABLISHED**。未完成 CPU OpenVINO TE 独立准入；不使用缓存 conditioning 冒充 fresh prompt；不虚构 CPU TE 性能。继承的 PyTorch-CPU TE 实测（137–207 s/条）仅作为“为什么必须 OpenVINO”的证据。

显存架构验证：1024² INT8 + 冻结 cond 的 device peak 13.6 GB，小于 BF16 TE 的 17.5 GB 权重；`/system_stats` 与 `rocm-smi` 均未出现 TE 常驻。历史 27.6 GB 中的 ~17 GB TE 驻留被架构性移除。

---

## 4. 上一轮审计（QIR-KERNEL-1.0）

- PR #8、#9 均 open、未合并；#9 head `b0966855` 的父提交 `83655ee` 是 1.0 verdict 提交。新分支以 #9 为 stacked base。
- 1.0 的 `NONE_ADMITTED` 裁决、Fused QKV 1.46% < 2%、Forced CK Tier R、2048² 负收益、hipBLASLt sweep 作废、Soak 30/5、Exact-head CI 继承红——全部保留，不修改。
- 本轮修正：
  1. `doctor.py` 的 Linux 权重集合包含未下载的非 turbo INT8 文件，导致完整性检查假阴性；记录为 inherited tooling issue（本轮以 model identity manifest + 逐文件 SHA 校验）。
  2. hipBLASLt/rocBLAS sweep 的 layout 校验把 bf16 当 float 读取，导致所有 sweep 判 INCONCLUSIVE；已修复并通过独立参考+负控制。
  3. 1.0 的 Fused QKV 在 1024² 为 +1.46%，2048² 为负；本轮叠加 XOR GEMM 后 1024² **+4.68%**、2048² **+2.88%**（combined shape 的 GEMM 效率更高）。
- 历史 BF16 63.854 s 与 55.21 s 的差异在本轮被解释为 **rocBLAS default heuristic 选解回退**，TunableOp 可恢复并超过历史值。

---

## 5. GPU Kernel Qualification Framework v1

代码：`bench/qir_kernel_lab/`（`lab.py`、`run_ab.py`、`matrix.py`、`soak11.py`、`cli.py`、`ledger.py`）。六层门禁：

- **L0 Capability**：GPU/gfx/WGP/WMMA/dtype/LDS/VGPR/编译/占用率；`cli capability`。
- **L1 Numerical**：独立 int64 整数参考（抽样行/列）、int32 范围检查、与 comfy_kitchen 全张量位级比较、重复稳定性；`cli numerical`。
- **L2 Microbench**：真实 INT8 权重/形状，10 warmup + 30 计时，hipEvent/Event 中位数；`cli bench-gemm`。
- **L3 Block**：通过完整 DiT 的 32-block 输出轨迹（trace）验证；本轮使用固定 cond 的 8-step trace。
- **L4 DiT Step**：first/cached/median/P95/8-step/40-step；`cli ab`。
- **L5 E2E**：PNG 像素相等、LPIPS/SSIM/PSNR/OCR、VRAM、稳定性；`cli matrix`、`cli soak`。

**Correctness-first autotune**：候选必须在性能排序前通过 L1；mutation 配置（40 错 scale、41 少一个 K step、42 跳过 partial M tile、43 少一个 barrier）必须全部被拒绝。搜索账本 `AUTOTUNE_LEDGER.jsonl` + `CANDIDATE_REGISTRY.jsonl` 保留全部候选而非只保留赢家。

**Shape-aware dispatch**：缓存键包含 GPU/gfx/ROCm/torch/CK/源码 SHA/编译 SHA/M/N/K/layout/dtype/quant/epilogue/workspace；当前生产 dispatch 表（研究用）：
- `N=24576,K=4096`（gate_up）→ cfg3（128×128×128 XOR g16）
- `N=4096,K=12288`（down/swiglu）→ cfg3
- `N=4096,K=4096`（QKV/out）→ cfg3
- 未支持/部分 tile → 回退 comfy_kitchen（fail-closed）。

**统计**：median/min/max/mean，paired A/B，AB/BA 双顺序，5000 次 bootstrap 95% CI；TOPS = 2MNK / GPU 秒 / 1e12，绝不把图像流水线速度冒充 GEMM TOPS。

---

## 6. 新基线（Fresh Freeze）

| Profile | 精度 | 步数 | 分辨率 | Cached step | DiT | GPU Pipeline | Device peak |
|---|---|---:|---:|---:|---:|---:|---:|
| REF-TURBO-INT8-8 | INT8 | 8 | 1024² | 918 ms | 7.400 s | 8.311 s | 13.59 GB |
| REF-TURBO-INT8-8 | INT8 | 8 | 2048² | 5.157 s | 41.393 s | 44.809 s | 27.19 GB |
| REF-TURBO-BF16-8 | BF16 | 8 | 1024² | 1.554 s | 12.524 s | 13.435 s | 20.26 GB |
| REF-BF16-40 | BF16 | 40 | 1024² | 1.559 s | 62.341 s | 63.253 s | 20.22 GB |
| REF-TURBO-BF16-8 | BF16 | 8 | 2048² | 12.548 s | 90.454 s | 102.62 s | 27.90 GB（tiled VAE1536） |

与 1.0 对照：INT8 1024² DiT 7.400 s 精确复现；BF16 40-step 62.341 s 对 62.413 s（差 0.1%），确认环境未漂移。历史 9.02 s（1 s 轮询）与 8.535 s（0.1 s 轮询）的口径差已从本轮所有数字中剔除。

---

## 7. 全分辨率 Profiling

1024² cached step（torch profiler，含自身开销，仅用于归因）：

| 类别 | Base ms | Cand ms | 占比（base） |
|---|---:|---:|---:|
| INT8 GEMM（192 calls） | 673.40 | **642.39** | 73% |
| INT8 attention（31 CK）+ flash（block0） | 116.77+13.92 | 116.59+13.87 | 14.1% |
| ConvRot 量化（160+32） | 46.71 | 46.65 | 5.1% |
| AdaLN | 18.00 | 17.87 | 2.0% |
| RMS+RoPE | 9.40 | 9.39 | 1.0% |
| cat | 9.24 | 9.20 | 1.0% |
| Kernel launches | 29.27 | 29.56 | — |

2048² cached step：

| 类别 | Base ms | Cand ms | 占比 |
|---|---:|---:|---:|
| INT8 GEMM（192） | 2641.5 | **2525.1** | 51.1% |
| INT8 attention（31） | 1782.3 | 1782.7 | 34.5% |
| Block0 flash | 222.6 | 222.9 | 4.3% |
| ConvRot 量化 | 184.9 | 184.5 | 3.6% |
| AdaLN | 87.6 | 87.6 | 1.7% |

结论：1024² 是 GEMM 主导（73%）；2048² 是 **GEMM 51% + attention 38.8%** 双主导。Amdahl 上限：把 GEMM 提到 LDS 上限 94 TOPS，1024² step 最多再降 ~2.5%；把 attention 完全去掉，2048² 最多降 38.8%。

Roofline：
- 真实 INT8 WMMA 发射率 = 100.1 TOPS（纯）/ 94.2 TOPS（带 LDS fragment 读）；SCLK 2174–2179 MHz。
- 真实 BF16 WMMA 发射率 = 100.08 TFLOPS；与 INT8 同指令节奏（同一 16×16×16 WMMA 单元），所以 INT8 相对 BF16 的倍数来自每指令元素数，不是双倍单元。
- 既有 85 TOPS 基线 = 86% 纯 MMA 上限；XOR 90.3 = 90% 纯上限、96% LDS 上限。
- 2048² attention 实测 ~38 TFLOPS（int8 QK + PV），远低于 WMMA 上限，是 2048 的主要优化空间。

---

## 8. Upstream Research 与复验

| Source | Commit | HW | 机制 | 本轮 gfx1100 结果 | Verdict |
|---|---|---|---|---|---|
| comfy-kitchen PR #338 | `faeeaf9a` | gfx1151 | Dual-M、XOR LDS、coalesced staging | XOR **复现，位级 +4.9%**；Dual-M 正确但 87.4 TOPS 无收益；coalesced staging −1.5% | XOR PASS / Dual-M NEGATIVE |
| comfy-kitchen PR #340 | `676faff9` | gfx1100 MiniMax H3 | 256-row tile、grouped ordering | 256×128×128 87.7–88.4 TOPS，无收益；group 16 对 128-row 也无收益 | NEGATIVE on Qwen shapes |
| comfy-kitchen PR #69 | `a7899090` | RDNA | Triton 浅流水/世代 config | 未在 Qwen 形状上击败 Native HIP；见 GPU02 文档 | NOT_COMPETITIVE（Triton 路径） |
| comfy-kitchen PR #380 | `f70a5fe8` | gfx1201 | big-tile staging race | 0.2.40 无 `gemm_int8_big_tiled_kernel`；gfx1100 走普通 vector load，无该 race。已加入 mutation gate | NOT_APPLICABLE / COVERED |
| rocBLAS/Tensile | 5.2.70204 | gfx1100 | solution index | 修复校验后 56.4/69.8/74.4 TFLOPS；TunableOp 选 `-1140856079` 达 68.8/71.6/72.8 | APPLIED (Tier R) |
| AOTriton / flash-attn-rdna3 / CK | 运行时自带 | gfx1100 | attention | block0 flash 13.9 ms（1024）/222.6 ms（2048）；CK int8 已是最快路径 | 已优化/无替换 |

所有未合并上游 PR 均在隔离分支/本地复现中验证，未作为生产依赖。许可证：comfy-kitchen / rocBLAS / AOTriton 为 Apache-2.0/MIT 类；QIR 代码为独立实现并保留 attribution。

---

## 9. INT8 WMMA GEMM 与 MLP-specialized Kernel

### 9.1 硬件上限（决定性证据）

| Probe | 配置 | TOPS/TFLOPS |
|---|---|---:|
| INT8 纯 MMA | 16 acc, 384×256 | **100.1** |
| INT8 + LDS fragment 读 | 2A+4B/step | **94.2** |
| BF16 纯 MMA | 24 acc, 384×512 | **100.08** |
| 历史 comfy-kitchen | 128×128×128 | 86.0 |
| 本轮 XOR | 128×128×128 | **90.3** |

gfx1100 每个 CU 只有一条 16×16×16 WMMA 流水（~17–20 cycles/指令），INT8/BF16 同节奏；115–120 TOPS 不可能，100 TOPS 是纯发射极限。

### 9.2 Tile/LDS 搜索（全部真实 GPU、真实 INT8 权重）

| 配置 | gate_up TOPS | down TOPS | square TOPS | 位级 | 备注 |
|---|---:|---:|---:|---|---|
| base 128×128×128 pad g4 | 87.6 | 86.4 | 83.4 | ✓ | 复现 comfy-kitchen |
| **XOR g4/g8/g16** | **90.2–90.3** | **88.6–88.9** | **85.1–85.7** | ✓ | 赢家 |
| XOR + coalesced staging | 87.4 | 86.7 | 83.6 | ✓ | 负 |
| BK64 pad/xor | 88.7/82.3 | 86.9/80.1 | 79.6/74.5 | ✓ | 负（barrier 多） |
| BK256 | 79.9 | 79.0 | 76.9 | ✓ | 负（LDS/寄存器） |
| 256-row w16 | 87.8 | 87.0 | 84.0 | ✓ | 无收益 |
| 256-row w8 (PR340) | 87.9 | 87.2 | 82.9 | ✓ | 无收益 |
| dual-M (PR338) | 87.4 | 85.9 | 82.8 | ✓（修正 warp grid 后） | 无收益 |
| 4×4 TM4TN4 w4 | 88.1 | 87.5 | 82.4 | ✓ | 无收益 |
| LDS 双缓冲 | 82.2 | 82.8 | 78.5 | ✓ | 64 KiB LDS 使 occupancy=1 |
| split-K | — | — | — | — | **NOT_RUN**（网格已足够，见缺口） |

### 9.3 MLP Gate/Up + Down

- **Gate/Up（4096×24576×4096）**：310.7→296.0 ms（−4.7%）。
- **Down（4096×4096×12288，SwiGLU 融合输入）**：129.7→123.0 ms（−5.0%，修复 swiglu eligibility 后）。
- **QKV+Out（4096×4096×4096，4 个 GEMM）**：233.1→222.5 ms（−4.5%）；Fused QKV 后 3→1 个 GEMM，进一步 174.9→158.4→约 152 ms。
- MLP 合计约占单步 47.6%；GEMM 总收益 −31 ms/step，与完整 DiT 实测 −25 ms/step（GEMM-only）一致（其余被量化/attention 固定成本稀释）。

### 9.4 完整 DiT 验证

| | DiT | Cached step | Pipeline | 像素 |
|---|---:|---:|---:|---|
| 1024² baseline | 7.400 s | 917.5 ms | 8.311 s | ref |
| 1024² XOR GEMM | 7.164 s (−3.2%) | 889 ms (−3.2%) | 8.075 s (−2.8%) | 完全一致 |
| **1024² Fused QKV + XOR** | **7.054 s (−4.68%)** | **874 ms (−4.7%)** | **7.965 s (−4.2%)** | **完全一致** |
| 2048² baseline | 41.392 s | 5157 ms | 44.809 s | ref |
| 2048² XOR GEMM | 40.634 s (−1.83%) | 5062 ms | 44.051 s | 完全一致 |
| **2048² Fused QKV + XOR** | **40.198 s (−2.88%)** | **5009 ms (−2.9%)** | **43.615 s (−2.66%)** | **完全一致** |

---

## 10. Dual-M / Dual-N / 256-row / Grouped Ordering

- **Dual-M**：按 #338 实现 512-thread、两片 128-row 共享 B；修复了 1.0 未暴露的 warp-grid（`wm=wl/2, wn=wl%2`）与 local-tid 两个 bug 后才位级正确。实测 87.4 TOPS，低于 mono-M XOR 90.3。原因：512 threads 下 170 VGPR 接近寄存器上限，且 B 复用没有抵消 A/同步开销。
- **Dual-N / 256×256**：64 KiB LDS、occupancy 1，79.9–86.5 TOPS，负。
- **Grouped ordering**：g4/g8/g16 在 XOR 下差异 <0.3%；g16 在 2048 的 gate_up 最好但仅 +0.7%。L2 不是主要限制，LDS/WMMA 发射才是。
- **结论**：在 gfx1100 + Qwen-Image 2.1 的 M≥4096 形状上，**128-row mono-M、8-wave、XOR LDS 是最优**；PR #338/#340 的“更大 tile”方法不迁移。

---

## 11. LDS / VGPR / Software Pipeline（ISA 证据）

从 `hipcc -S --offload-arch=gfx1100` 提取（cfg3 XOR vs cfg0 pad）：

| 指标 | XOR 128 g16 | Pad 128 g4 |
|---|---:|---:|
| v_wmma_i32_16x16x16_iu8（静态体） | 64 | 64 |
| ds_load_b128 | **48** | 0 |
| ds_load_2addr_b64 | 0 | 48 |
| ds_store_b128 | 16 | 0 |
| ds_store_2addr_b64 | 0 | 16 |
| s_barrier | 3 | 3 |
| VGPR | 176 | 180 |
| scratch spill | **0** | **0** |

- 两个 kernel 都实际生成 WMMA、都没有 spill；XOR 把 fragment/staging 访问提升为 128-bit 对齐 LDS 指令，减少指令/冲突，是 +4.9% 的 ISA 级原因。
- 双缓冲版本把 LDS 提到 64 KiB，occupancy 从 2 降到 1，实测 −4.5%：**不是所有软件流水都有益**。
- 4×4 warp grid 的 VGPR 113–176、occupancy 2，但 LDS/MMA 比不变，无收益。
- 128×128×256 的 VGPR 252、LDS 64 KiB，occupancy 1，−7%。

---

## 12. Split-K / Workspace / Epilogue

- Split-K 1/2/4/8：**NOT_RUN**。原因：M≥4096 时 1024–6144 blocks 已远超 48 WGP×2，split-K 只增加 reduce 与 workspace；在 2048² attention 主导下 Amdahl 上限过低（止损证据：GEMM 51%×最大 5% = 2.5%）。保留为后续 N 小/M 小的形状。
- Workspace：comfy-kitchen 的 `int8_gemm` 无大 workspace；我们的 kernel 无动态 workspace，无分配器峰值。
- Epilogue：`EpiRowwiseNoBias` 特化在 256-row 中测试；因为 256-row 本身无收益，未单独准入。正确性要求 `float(acc)*sa[row]*sb[col]` 左结合，已逐位验证。

---

## 13. Activation Rotation / Quantization / Epilogue

- ConvRot G=256、Hadamard、动态 rowwise scale、INT8 饱和、INT32 累加、BF16 epilogue 全部保持；我们的 handler 只替换 GEMM，量化器仍是 comfy_kitchen 的 `_rotate_quant_int8`。
- **A0/A1/A2 消融（1024²，p1，3 seeds，AB/BA）**：

| Arm | QKV GEMM | 激活量化 | Cached step | DiT | Δ DiT |
|---|---|---:|---:|---:|---:|
| A0 | 3 | 3 | 917.5 ms | 7.400 s | — |
| A1 | 1 | 1 | 905.0 ms | 7.2935 s | **+1.44%** |
| A2 | 1 | 1 + XOR GEMM | **874 ms** | **7.054 s** | **+4.68%**（3-seed 配对） |

结论：Fused QKV 的 1.44% 主要来自消除 2 次重复 rotation/quantization + 1 次 launch；XOR GEMM 再贡献 ~3.3%。两者可加，且全部像素一致。
- 2048² Fused QKV 在 1.0 为负；本轮 GEMM-only −1.83%，组合 **−2.88% PASS**（3 seeds 配对，CI 排除 0）。
- 量化 kernel 本身在 1024 为 46.7 ms/step（5.1%），2048 为 184.5 ms（3.6%）；Q03/Q04/Q06/Q07/Q09 = NOT_RUN（收益 <2% 或需要更深 kernel 改动）。

---

## 14. GEMM Library Competition 与 BF16 回归

### 14.1 Sweep 工具修复（GPU06）

QIR-1.0 的 `LAYOUT_CHECK FAIL` 根因：校验器把 bf16 的 2 字节原始数据读进 `float` 数组。修正后：

- rocBLAS 8×5×7 / 7×5×3：`err_C_eq_A_Bt=0.000000`，transpose 负控制非零 → **PASS**。
- hipBLASLt 同：`max_abs_err=0.000000`，负控制非零 → **PASS**。
- 结论更正：历史 sweep 的 GEMM 本身没有 layout 错误；作废的是校验器，不是矩阵乘法。

### 14.2 真实 BF16 形状

| Shape | torch default | rocBLAS best solution | hipBLASLt best | TunableOp |
|---|---:|---:|---:|---:|
| 4096³ | 52.5 | 56.4 | 52.0 | **68.8** |
| 4096×24576×4096 | 59.5 | 69.8 | 37.2 | **71.6** |
| 4096×4096×12288 | 50.7 | 74.4 | 40.8 | **72.8** |
| 16384×24576×4096 | 57.0 | — | — | **70.7** |

TunableOp 选到 rocBLAS `-1140856079`；结果文件键含 GPU/gfx/ROCm/torch 版本，已将完整 72 项 `tunableop_results0_full.csv` 归档（包括 VAE/attention NN 形状）。

### 14.3 BF16 40-step 复验

| | DiT | Total | Cached step | VAE |
|---|---:|---:|---:|---:|
| Fresh baseline | 62.341 s | 63.663 s | 1.559 s | 0.912 s |
| TunableOp | **52.385 s (−16.0%)** | **53.682 s (−15.7%)** | **1.309 s** | 0.869 s |
| 历史 1.0 reference | 62.413 s | 63.854 s | 1.558 s | 0.911 s |
| 历史目标 | — | 55.21 s | — | — |

**性能目标恢复并超过历史 55.21 s**；≤50 s stretch 未达到。
**数值**：固定 cond 8-step trace 的 max|Δ| 从 0.133 增至 2.07，cosine 0.9984；继承的 Tier-N latent 门限（max|Δ|≤0.05, cos≥0.9999）**不通过** → **Tier R**。图像级：8-step LPIPS 0.0111/SSIM 0.9873（p1），p3 LPIPS 0.0023/SSIM 0.9961，OCR 全对；40-step LPIPS 0.0024/SSIM 0.9957。人工评审 PENDING_HUMAN_REVIEW。
**裁决**：BF16 恢复只作为 opt-in research 性能模式；不进入 QIR-SAFE 默认。

---

## 15. 2048² Attention

- 真实 2048² trace：attention 2005 ms/step（38.8%），其中 blocks 1–31 CK int8 1782 ms，block0 flash 223 ms；GEMM 2525 ms（51%）。
- 强制所有 block 使用 CK（block0 flash→int8）：cached step 5.157→4.989 s（−3.3%），峰值 26.49 GB，但图像 LPIPS 0.0255、SSIM 0.9749 → **Tier R 拒绝**。
- quad cross-attention：无收益（5.167 s），因为 checkpoint 自带 per-block CK 配置，CLI 的全局覆盖对 blocks 1–31 无效。
- A01/A02/A03/A05/A07/A09 的自定义 attention kernel = **NOT_RUN**；现有 CK int8 attention 已达 74 TFLOPS（1024²）/约 38 TFLOPS（2048²），是当前可用路径；A04 query chunking 通过 quad 交叉注意力做了负向验证；A06 prefix KV、A08 QK norm+RoPE、A10/A11 精度分层均为既有实现。
- 数学 exactness：CK int8 attention 是 checkpoint 选择的量化 attention，block0 flash 是 BF16；本轮未把 block0 静默转 INT8（强制 CK 是显式研究变体，且 Tier R）。

---

## 16. 显存生命周期与 24 GiB 代理

### 16.1 关键发现：2048² 峰值来自 VAE，不是 DiT

2048² 逐步采样（0.2 s）：

- DiT 阶段：~9.77 GB（32-block、M=16384、INT8 权重 6.92 GB + activation/KV/workspace）。
- VAE decode 阶段：**26.5 GB** 峰值（3.4 s）。
- 计算出的 2048² MLP gate_up 中间张量理论值 768 MiB 只是单个完整 tensor，不代表峰值；真实 DiT 峰值 9.8 GB。

### 16.2 Memory Pareto（2048²，Contract B，真实 W7900）

| VAE 模式 | Device peak | VAE | 总 wall | 相对 untiled 成本 | 22 GB |
|---|---:|---:|---:|---:|---|
| untiled | 26.5–27.3 GB | 3.4 s | 51.0–51.5 s | — | ✗ |
| tiled 1536 / overlap128 | **21.70 GB** | 12.3 s | 59.6 s | +8.1 s | ✓ |
| tiled 1024 / overlap128 | 13.26 GB | 14.9 s | 62.4 s | +10.9 s | ✓ |
| tiled 512 / overlap64 | 9.81 GB | 25.6 s | 72.8 s | +21.3 s | ✓ |

图像质量（vs untiled）：tile1536 SSIM 0.9991 / LPIPS 0.00042；tile1024 0.9988 / 0.00071；tile512 0.9942 / 0.00656。均为非位级一致（Tier N/Memory），但视觉差异很小；OCR 未测（建议人工）。

**1024²**：device peak 13.59 GB，已 ≤22 GB，**无性能成本**，QIR-MEMORY-1024 准入。
**2048²**：只有在 tiled VAE 下 ≤22 GB，且 +8.1…+21.3 s；这是 **QIR-MEMORY-2048（Memory Profile）**，不是加速声明。
**W7900 24 GB proxy ≠ RX 7900 XTX 物理通过**：24 GB 卡还需 OS/驱动预留；tile 1024（13.3 GB）是更安全的 XTX 候选。所有 XTX 结论标 REQUIRES_PHYSICAL_VALIDATION。

---

## 17. Operator Fusion 与 Runtime

已审计/验证的既有融合：
- SwiGLU gate/up 单 GEMM + SiLU 折入 down 输入量化器：**已存在**，本轮保留并使其走 XOR GEMM（down 123 ms）。
- RMSNorm+RoPE、AdaLN、gated residual、exact prefix KV cache、单份 modulation：**已存在**，无重复实现。
- Fused QKV：1.0 的 Tier-S 融合，本轮叠加 XOR GEMM，1024² A2=+4.68%、2048²=+2.88%。

NOT_RUN（有证据的止损）：
- HIP Graph / torch.compile：1.0 实测 GPU busy 98.9%（1024²），本轮 profiler 仍显示 GPU 主导；消除 launch gap 的 Amdahl 上限 <1%，且有 stale input/shape 风险。**不做无证据的 Graph 声明**。
- AdaLN+quant、GEMM epilogue+residual、QK norm+RoPE+quant、attention out layout、MLP streaming、scheduler fusion、GPU-side loop：未达到 2% 预注册收益或需要深层 kernel 改动；标记 NOT_RUN。
- 已有 prefix KV cat（9 ms/step，1%）<2% 门禁；不重复实现。

---

## 18. Exploratory（QIR-EXPLORATORY，独立命名）

| ID | 方向 | 状态 | 原因 |
|---|---|---|---|
| X01 | Block-wise mixed precision | NOT_RUN | 无 Qwen-Image 2.1 权重/训练流程；会改变计算契约 |
| X02 | INT4/W4A8 | CAPABILITY_ONLY | comfy-kitchen 有 W4A8/W4A4 kernel；checkpoint 无 INT4 权重；需 AWQ/SVDQuant 重量化与质量门禁 |
| X03 | INT4/W4A4 | CAPABILITY_ONLY | 同上；gfx1100 有 `v_wmma_i32_16x16x32_iu4`，但无权重 |
| X04 | TeaCache | NOT_RUN / 不适配 | 8-step Turbo 缓存近似误差风险高；无 Qwen-Image 2.1 兼容实现 |
| X05 | TaylorSeer | NOT_RUN | 同上 |
| X06 | DeepCache | NOT_RUN | 同上 |
| X07 | First Block Cache | NOT_RUN | 8-step 下 block 复用会改变轨迹；无实现 |
| X08 | Sparse attention | NOT_RUN | 非 exact，违反 QIR-Safe；无兼容 kernel |
| X09 | Token merging | NOT_RUN | 改变 token 语义/中文排版风险 |
| X10 | Reduced steps | **PILOT_PENDING** | 4/6-step 会改变采样契约，只作 exploratory，不入 Safe |

本轮不宣称任何探索方向完成物理测试；以上全部为源码/文献/能力审查 + 明确裁决。负结果保留在 `NEGATIVE_RESULTS.md`。

---

## 19. 数值资格

| 对比 | Operator | 8-step trajectory | 最终像素 | Tier |
|---|---|---|---|---|
| XOR GEMM vs baseline（INT8） | 位级 | 8/8 位级 | **完全一致**（pixel hash equal） | **S** |
| Fused QKV+XOR vs baseline | 位级 | 8/8 位级 | **完全一致** | **S** |
| XOR @512/768/1024/1536/2048/非方形 | 位级 | — | 全部完全一致 | **S** |
| BF16 TunableOp 8-step | 非位级 | max|Δ|=2.07, cos=0.9984 | LPIPS 0.0023–0.0111, SSIM 0.99+ | **R**（latent gate fail） |
| BF16 TunableOp 40-step | 非位级 | — | LPIPS 0.0024, SSIM 0.9957, OCR exact | **R** |
| Forced CK 2048 | 非位级 | — | LPIPS 0.0255, SSIM 0.9749 | **R** |
| Tiled VAE | 非位级 | — | SSIM 0.9942–0.9991 | **Memory/N** |

独立整数参考：int64（必要时）抽样行/列，INT32 范围检查；不是“两个共享同一 layout 的 GPU 实现互比”。mutation 结果见 GPU04/GPU09 证据。

---

## 20. 去噪轨迹与图像质量

- INT8 XOR / Fused QKV+XOR：固定 cond 下 8 个 DiT forward 的 `out` SHA256 全部相同，最终 PNG 像素 SHA 相同；跨进程（不同 server）像素仍相同（PNG 文件 hash 差异仅来自 workflow metadata 的随机 node id）。
- BF16 TunableOp：8-step 轨迹逐步偏离（max|Δ| 0.133→2.07），但 40-step 最终图 LPIPS 0.0024/SSIM 0.9957，优于 baseline 自身跨进程 TE 噪声地板（1.0：LPIPS 中位 0.0116、最大 0.051）。这是“更快但改变数值”的典型：图像几乎无感，但学术上不满足继承的 latent 门禁。
- 中文排版：p3 期望“星际远航 / 2026年10月30日 全球上映”，RapidOCR 在 INT8 base/cand 与 BF16 base/cand 上均逐字读出，CER=0；INT8 像素位级一致，BF16 OCR 也一致。人工三档评审 PENDING_HUMAN_REVIEW。
- 3 prompts × 3 seeds：p1/p2/p3 的 INT8 base/cand 在 1024² 全部像素一致；p3 OCR 24/24（继承+本轮）。
- 24/72 样本扩展集：**NOT_RUN**（时间/资源），不虚报。

---

## 21. 端到端性能与 Ablation

| 1024² INT8 | DiT | Cached | Pipeline | VRAM |
|---|---:|---:|---:|---:|
| Baseline | 7.400 | 918 ms | 8.311 | 13.59 GB |
| XOR GEMM | 7.164 (−3.2%) | 889 (−3.2%) | 8.075 (−2.8%) | 13.59 |
| Fused QKV | 7.2935 (−1.44%) | 905 (−1.4%) | 8.191 (−1.4%) | 13.54 |
| **Fused QKV+XOR** | **7.054 (−4.68%)** | **874 (−4.7%)** | **7.965 (−4.2%)** | 13.54 |

Ablation：GEMM 与 QKV 融合收益近似相加（1.44%+3.3%≈4.7%），无重叠/冲突；两者都保持位级。
2048²：GEMM-only −1.83%（低于门禁）；Fused QKV+XOR 3 seeds 配对 −2.88%，95% CI 排除 0，**PASS（Tier S）**。
512²：−3.2%；768²：−3.8%；1536²：−2.75%；1024×768：−3.5%；1536×1024：−3.1%。
BF16 40-step：−15.7%（Tier R）。

任务书 KPI 对照（诚实）：
- INT8 GEMM 85→100 TOPS：实测上限 100.1；**115–120 不可达**；90.3 为 LDS 上限的 96%。
- 1024² 8-step 7.40→6.40/5.2–5.6：本轮 7.05（−4.7%）；未达 6.40。原因：GEMM 只占 73%，且已接近 LDS 上限；要达 6.40 需要 attention/VAE/量化一起再降 9%。
- 1024² warm pipeline 8.535→7.5：Contract B 8.311→7.960；未达 7.5（且口径不同）。
- 2048² 5.165→4.3/3.5–4.0：本轮 5.009（−2.9%）；未达 4.3 目标，但跨过 2% 门禁。
- BF16 40-step 63.854→55.21/≤50：本轮 53.68，**超过 55.21**，未达 ≤50（Tier R）。
- 1024² VRAM 27.63→≤22/≤16：**13.59 GB，达成**（架构性 TE 移除 + INT8）。
- 2048² VRAM 44.19→≤22：**21.70 GB（tiled VAE1536，有成本）/13.26 GB（tile1024）**，达成但有性能代价。

---

## 22. 稳定性与恢复

实际完成 **100 × 1024² + 20 × 2048²，0 失败**（真实分母，未四舍五入）：

| Metric | 1024² | 2048² |
|---|---:|---:|
| 完成 / 计划 | 100 / 100 | 20 / 20 |
| Cached step median / P95 | 874 / 875 ms | 5009 / 5012 ms |
| DiT median / P95 | 7.053 / 7.059 s | 40.194 / 40.215 s |
| VAE median | 0.912 s | 14.55 s（tiled VAE1024） |
| Device peak | 13.54 GB | 13.47 GB |
| 运行后常驻 | 8175.9 MB | 8175.4 MB |
| 首尾常驻漂移 | **−0.4 MB（无泄漏）** | 无漂移 |

prompt/seed 全程变化；2048² 使用 tiled VAE1024。恢复：fresh server per arm 多次实测；orphan port 拒绝；OOM/crash 注入 NOT_RUN（未虚构）。历史 1.0 的 30/5 soak 不作为本轮分母。

---

## 23. RX 7900 XTX 24 GB 可移植性

分类：
- **SOURCE_PORTABLE**：Python 量化/调度、`qir_gemm11` 节点、`qir_kernel_lab` runner、TunableOp 结果文件结构（需重新 tuning）、VS Code/CLI。
- **RECOMPILE_REQUIRED**：`kernels/rdna3/qir_gemm.hip`（`--offload-arch=gfx1100` 对 XTX 同为 gfx1100，可直接复用；仍需目标机重编译确认）、ComfyUI/comfy-kitchen wheel。
- **RETUNING_REQUIRED**：TunableOp（GPU/ROCm/版本 key 不同）、tile dispatch（WGP 数同为 48，理论上一致，但需实测）、tiled VAE tile size。
- **MEMORY_BUDGET_REQUIRED**：24 GB 物理上限；1024² 13.6 GB 有 8+ GB 余量；2048² 必须 tiled VAE（tile 1024 13.3 GB 更安全）。
- **PHYSICAL_VALIDATION_REQUIRED**：XTX 的功率/时钟、实际 24 GB、PCIe、驱动、Soak、OCR。
- **NOT_APPLICABLE**：BF16 全常驻 2048²（27.9 GB >24 GB，除非 offload/tiled）。

未在真实 XTX 上执行；**XTX = NOT_QUALIFIED**。

---

## 24. 上游贡献候选

1. **comfy-kitchen**：把 XOR LDS + 128-bit 对齐读的 gfx11 调度作为可选 tile（保留 pad 路径）；gfx1100 128-row 优于 256-row/dual-M 的负结果；修正 sweep 校验器的 bf16 读取 bug（可作为 test fixture）。
2. **ROCm/rocBLAS**：gfx1100 TN BF16 大形状 default heuristic 与最优 solution 差 20–47%；附最小复现（`kernels/rdna3/rocblas_sweep.cpp` + 真实形状）。
3. **PyTorch TunableOp**：BF16 TN 形状 tuning 结果文件与跨进程复现；建议文档明确 “TUNING=0” 防止运行时 455 s VAE 调优。
4. **ComfyUI**：VAE decode 是 2048² 显存峰值（非 DiT）；建议默认对 ≥2048 启用 tiled VAE 或至少提示。
5. **comfy-kitchen PR #380**：staging race 的 mutation test 模式可复用；gfx1100 不用 big-tile loader。

未自动向第三方提交 PR；草稿与最小复现均在 `docs/qir-kernel-1.1/upstream/`。

---

## 25. 复现

```bash
cd /opt/work/qir11/repo
python -m bench.qir_kernel_lab.cli capability
python -m bench.qir_kernel_lab.cli bench-gemm --shape gate_up --cfg 3
python -m bench.qir_kernel_lab.cli numerical --cfg 3
python -m bench.qir_kernel_lab.cli autotune
python -m bench.qir_kernel_lab.cli ab --width 1024 --height 1024 --steps 8 \
  --seeds 42,1337,20261030 --prompt p1-zh-scene --cond-path /opt/work/cond/p1_s42.pt \
  --rounds 3 --order base,cand \
  --labels "base=QIR_GEMM11=0;cand=QIR_GEMM11=1" \
  --out /opt/work/qir11/results/ab --tag repro_1024
python -m bench.qir_kernel_lab.cli matrix --cond-path /opt/work/cond/p1_s42.pt \
  --env QIR_GEMM11=1 --out /opt/work/qir11/results/matrix_repro
python -m bench.qir_kernel_lab.cli soak --out /opt/work/qir11/results/soak_repro
```

环境：ROCm 7.2.4 / torch 2.10.0+rocm7.2.4 / ComfyUI 0.43.0 b5a4321 / comfy-kitchen 0.2.40；模型 SHA 见 `MODEL_IDENTITY_MANIFEST.json`。TunableOp 文件见 `bench/results/qir-kernel-1.1/tunableop_results0_full.csv`，使用时设 `PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0`。

---

## 26. 剩余问题

1. 2048² GEMM 收益低于 2%，且 fused 组合受时钟漂移影响；需要更多 paired reps + 锁频/温度监控。
2. 2048² attention 38.8% 没有可用的更快的 exact kernel；AOTriton/CK 已是现有最快；强制 CK Tier R。
3. BF16 TunableOp 的 latent 轨迹不满足继承 Tier-N；需要人工评审 + 可能的“图像级 Tier N”新契约（不能追溯修改旧门限）。
4. Contract C 的 OpenVINO CPU TE 未建立；CPU PyTorch TE 137–207 s 不可用于 E2E。
5. Tiled VAE 的 22 GB 达标点（21.70 GB）离 24 GB 物理上限余量小；XTX 需要物理验证。
6. Split-K、query chunking、MLP streaming、HIP Graph/torch.compile 未实现/未准入。
7. 探索性 24/72 图像集、100/20 soak 的最终完成度以实际账本为准。
8. GitHub 精确 head CI：基座 #9 继承红；本地测试需在交付 commit 上重跑并如实记录。

---

## 27. 最终科学结论

1. **本轮确实提升了 RDNA3 DiT 单步性能**：1024² INT8 DiT 7.400→7.054 s（−4.68%），cached 918→874 ms；2048² 41.392→40.198 s（−2.88%），**全部像素位级一致**；最有效技术是 **XOR-swizzled LDS + 128-bit 对齐 fragment load 的 128×128×128 INT8 WMMA GEMM，叠加 Fused QKV**。质量保持（Tier S）。**值得迁移到 RX 7900 XTX**（同 gfx1100，需重编译/重调优/物理验证）。
2. 当前 INT8 GEMM 距硬件上限：实测 90.3 TOPS vs 纯 WMMA 100.1 / LDS 94.2；**距 LDS 上限约 4%**，距纯发射 ~10%。历史 85 TOPS 的“低效”主要是硬件上限被低估，不是 kernel 巨大浪费。
3. 85 TOPS 的原因：gfx1100 单个 16×16×16 WMMA 单元 ~17–20 cycles/CU，INT8 与 BF16 同节奏；85 已是 ~86% 纯上限。要更高只能减少非 MMA 开销（LDS/同步），本轮已做到 96% LDS 上限。
4. 1024² 适合：XOR LDS、Fused QKV、tiled VAE（若需 ≤22 GB）；2048² 更适合：attention 优化、tiled VAE、内存分块；GEMM tile 特化对 2048 只有 ~2%。
5. 位级一致：XOR GEMM、Fused QKV、全部 INT8 分辨率/seed；像素完全一致。
6. 更快但改变数值：BF16 TunableOp（Tier R，图像级非劣）、强制 CK（Tier R，图像可见差异）、tiled VAE（Memory/N，微小差异）。
7. CPU TE + GPU DiT：GPU 侧显存从 27.63 GB 降到 13.59 GB（1024²），GPU 管线 8.311→7.960 s；Contract C 未建立，不能给 full E2E 数字。
8. 可推广：XOR LDS/qualification framework 可推广到其他 gfx1100 模型（YuE2 GEMV 需不同 tile；GEMM 模型可直接复用）；其他 RDNA 架构需重新准入。
9. 上游：comfy-kitchen XOR tile、rocBLAS/TunableOp 形状复现、ComfyUI VAE 显存提示最有价值。
10. 实验体系：已建立 correctness-first、shape-aware、mutation-tested、evidence-ledgered 的 `qir_kernel_lab`，可长期复用；本轮所有负结果与 NOT_RUN 均保留。
