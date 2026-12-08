# QIR-KERNEL-2.0 最终科研报告

**Linux 生产级、品质优先的 Qwen-Image 2.1 BF16 GPU 加速**
**W7900-class gfx1100 48GiB · ROCm 7.2.4 · PyTorch 2.10.0+rocm7.2.4**
**日期：2026-12-08 · 分支：`mission/qir-kernel-2.0-linux-quality-first`**

---

## 1. Executive Summary

1. **最大真实瓶颈**：在冻结 BF16 参考基线上，DiT cached step 的主要时间仍是
   GEMM（QKV/Attention-out/MLP gate-up/MLP down）。PyTorch 的 ROCm GEMM
   启发式对这些 TN 形状选到了明显偏慢的 rocBLAS solution；历史 QIR-1.1
   已经观察到这一点，但因为“最快 solution 不是 bitwise”而停在 Tier R。
2. **本轮解决的瓶颈**：把“最快”改成“**最快且 bitwise 完全相同**”的
   solution 选择。15 个真实形状全部找到 bitwise survivor，并写入绑定
   PyTorch/HIP/rocBLAS/hipBLASLt/gfx 指纹的 TunableOp 查找表。客户机
   **不 tune**，未知形状回退 stock。
3. **实测加速（参考基线，W7900）**：

   | 分辨率 | 步数 | DiT 基线 | DiT 优化 | 降幅 | E2E 降幅 | 品质 |
   |---|---:|---:|---:|---:|---:|---|
   | 1024×1024 | 24 | 37.488 s | 31.443 s | **16.13%** | 15.63% | 像素完全一致 |
   | 1024×1024 | 40 | 62.437 s | 52.390 s | **16.09%** | 15.76% | 像素完全一致 |
   | 1536×1152 | 24 | 73.818 s | 65.011 s | **11.93%** | 11.63% | 像素完全一致 |
   | 1920×1088 | 24 | 93.999 s | 84.458 s | **10.15%** | 9.93% | 像素完全一致 |
   | 1536×2048（12288 tok） | 24 | 169.301 s | 159.411 s | **5.84%** | 5.82% | 像素完全一致 |
   | 2752×1536 | 24 | 276.626 s | 259.793 s | **6.09%** | 5.93% | 像素完全一致 |

   1024² 达到 EXCELLENT（≥15%）；1536×1152 与 1920×1088 达到 GOOD（≥10%）；
   12288/16512 token 达到 PASS（≥5%）。高分辨率被完整 Attention 稀释；
   2752×1536 的精确 GEMM 为 6.09%（fresh repeat 5.71%）。K/V 布局的
   独立微基准有 30% cliff，但在真实 DiT 内未建立端到端收益
   （`NO_ESTABLISHED_GAIN_IN_MODEL`），不进入交付默认。

4. **品质**：EXACT。所有已测最终解码像素逐位一致；1024²/24 步的 24 个
   DiT forward 输出全部 bitwise 一致；15 个 GEMM 形状全部 bitwise 一致。
   不是 LPIPS/SSIM“接近”，而是完全相同。
5. **可立即交付孟总**：独立 Adapter + 配置 + 一键安装/复验/回滚；默认
   只在 W7900-class 指纹匹配时启用。
6. **需要目标机器验收**：RX 7900 XTX 24GB 物理验证（当前
   `TARGET_HARDWARE_PENDING`）；真实 F0 基线上的 A/B（产品源码不可访问）；
   原生编辑；16h 长稳；人工盲测。

---

## 2. Scope 与基线声明

任务指定的产品基线是孟总 BF16 F0（Runtime 74b9cb36，
`workers/comfy_nodes/qwen_f0.py`）。两个产品仓库在本环境均返回
`Repository not found`，F0/AITER 依赖也不在环境中。因此：

- **没有**声称已在真实 F0 产品上复现或加速；
- 本轮所有数字相对 `QIR20-REF-BF16-SDPA-W7900`：Qwen-Image 2.1 BF16 +
  ComfyUI 0.43.0 + PyTorch SDPA（AOTriton flash 优先）+ Euler/simple/
  CFG1/24/40 步 + 原生精确前缀 cache + 冻结 conditioning；
- GEMM 与 attention 是解耦的：GEMM 的绝对毫秒收益是真实的，但百分比会在
  F0 基线上变化，必须重测；
- 产品源码缺失项列入 `delivery/qir-kernel-2.0/PRODUCT_OWNER_REQUIRED_INPUTS.md`。

---

## 3. 历史研究对账

- QIR-1.1/1.2 的 INT8/VAE/注意力成果按原准入等级保留，不升级。
- 历史 BF16 TunableOp 40 步 62.341→52.385 s（−16.0%）是 **Tier R**，
  因为当时只比较了“最快 solution”，其 8-step 轨迹 max|Δ|=2.07、
  cos=0.9984，未过继承门禁；**本轮不把它当已验收成果**。
- 本轮重新做的不是“TunableOp 最快”，而是“bitwise survivor 中最快”；
  这是新的 EXACT 候选。
- VAE Conv3D→Conv2D 属上游独立任务，本轮未重开。

---

## 4. 性能计分表（物理实测）

基线/候选均为独立 server 进程，相同模型 SHA256、相同冻结 conditioning、
相同 seed、24/40 步、Euler/simple/CFG1。`E2E` 为请求墙钟（不含模型加载）。

| 分辨率 | 步数 | 基线 DiT | 候选 DiT | 降幅 | 基线 E2E | 候选 E2E | E2E 降幅 | 品质 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1024² | 24 | 37.488 s | 31.443 s | 16.13% | 38.836 s | 32.766 s | 15.63% | EXACT |
| 1024² | 40 | 62.437 s | 52.390 s | 16.09% | 63.765 s | 53.715 s | 15.76% | EXACT |
| 1536×1152 | 24 | 73.818 s | 65.011 s | 11.93% | 75.808 s | 66.987 s | 11.63% | EXACT |
| 1920×1088 | 24 | 93.999 s | 84.458 s | 10.15% | 96.280 s | 86.715 s | 9.93% | EXACT |
| 1536×2048 | 24 | 169.301 s | 159.411 s | 5.84% | 172.679 s | 162.625 s | 5.82% | EXACT |
| 2752×1536 | 24 | 276.626 s | 259.793 s | 6.09% | 281.033 s | 264.353 s | 5.93% | EXACT |

其他：

| 指标 | 结果 |
|---|---|
| VAE Decode | 未变（0.911–3.428 s，取决于分辨率） |
| Cold-start 首图 | 1024²/24：45.16→39.44 s（含模型加载，−12.7%） |
| First-use 编译成本 | 无新增；仅读 CSV（无 autotune） |
| GPU 显存 | 候选与基线相同（20.26–33.51 GB sampled） |
| GPU Energy/Image | 未可靠测量（容器无能耗计数器），不声称 |
| p50/p95 | 步级 p50/p95 见 evidence；E2E 样本不足，不报 p95 |

`2048×1536` 与 `1536×2048` token 数相同（12288）、DiT 形状相同，但未单独
执行，不填结果。

---

## 5. 瓶颈演化

（基于 1024² 与 2752×1536 的 torch profiler 归因；profiler 仅用于归因，
不作为性能成绩。）

1024² cached step（GPU 内核自时间，合计 1559.2→1297.7 ms）：

| 类别 | 基线 ms | 占比 | 优化后 ms | 占比 |
|---|---:|---:|---:|---:|
| GEMM | 1049.3 | 67.3% | 788.5 | 60.8% |
| Attention | 439.6 | 28.2% | 440.4 | 33.9% |
| Elementwise | 32.6 | 2.1% | 31.8 | 2.5% |
| AdaLN | 18.4 | 1.2% | 18.0 | 1.4% |
| Norm+RoPE | 9.6 | 0.6% | 9.5 | 0.7% |
| Copy/cat | 9.6 | 0.6% | 9.4 | 0.7% |

GEMM 内部：gate/up −17.2%，QKV+out −28.9%，down −32.1%，合计 −24.9%。
Attention 不变；高分辨率下 Attention 占比更高，因此 12288/16512 token 的
端到端收益只有 5.8–6.1%。MLP 激活、KV cat、AdaLN 均 <1–2%，不构成可覆盖
工程成本的热点。完整归因见 `GPU01_PROFILING_REPORT.md`。

详细数字见 `GPU01_PROFILING_REPORT.md` 与
`delivery/qir-kernel-2.0/evidence/OPERATOR_LATENCY.csv`。

---

## 6. 核心科学发现：Quality-constrained exact GEMM

### 6.1 原始瓶颈与源码根因

PyTorch ROCm 的 `at::cuda::blas::gemm` 走库启发式；rocBLAS 为每个形状
暴露 160 个 explicit solutions。启发式选中的不是该形状最快解。历史
QIR-1.1 的 `Gemm_Rocblas_-1140856079` 是最快解之一，但会改变 K 累加顺序，
在 0.28% 元素上产生 1 ULP 级别差异。

### 6.2 新方法

对每个真实形状：

1. 计算 stock `torch.mm` C0；
2. 枚举 160 个 rocBLAS solutions；
3. 每个 solution 在同样权重/激活上运行，`torch.equal` vs C0；
4. 只保留 bitwise survivors；
5. 在 survivors 里用 HIP Event 选最快；
6. 写入 TunableOp CSV，绑定版本 validator；运行时 `tuning=False`。

结果：`qkv/out` 选 `-1140856068`，`gate_up` 选 `-1140856061`，`down` 选
`-1140856068`。同一进程内 stock vs exact 的单算子收益 15.5%–30.9%
（15 形状全部 bitwise）；例如 4096³ 2.655→1.836 ms（−30.9%），
gate_up 4096×24576×4096 13.734→11.465 ms（−16.5%），down
4096×4096×12288 8.413→5.992 ms（−28.8%）。完整表见
`delivery/qir-kernel-2.0/evidence/GEMM_MICROBENCH_W7900.csv`。

### 6.3 数值证据

- 15 个真实形状：随机激活 + 真实权重，全部 `torch.equal`。
- 1024²/24 步：24/24 个 DiT forward 输出 bitwise 相同，输入 x 也相同
  （`DIT_TRAJECTORY_BITWISE.json`）。
- 最终解码像素：6 个已执行分辨率组合全部逐位一致。
- 未使用任何近似、低精度、稀疏、裁剪、降步数。

### 6.4 限制

- 只对 W7900-class 48GiB + 精确软件栈指纹生效；其他硬件 fail-closed。
- 12288/16512 token 的收益被 Attention 稀释到 5.8–6.1%，没有达到 10%
  理想目标；这是 EXACT 路径的真实上限，不通过放宽品质换性能。
- 产品 F0 基线的百分比需要重测。

---

## 7. 其他工作包裁决

| WP | 裁决 | 说明 |
|---|---|---|
| Q03 F0 Autotune | `BLOCKED_DEPENDENCY` | flash_attn/AITER 未安装，F0 源码不可访问；未伪造配置 |
| Q04 原生编辑 Attention | `INTEGRATION_NOT_PHYSICALLY_VERIFIED` | `qwen_f0.py` 与 `q21_target_fa` 不可读；只交付 fail-closed 语义 guard |
| Q05 Layout | `NO_ESTABLISHED_GAIN_IN_MODEL` | 独立微基准有 30% attention cliff、输出 bitwise；但 fresh 2752 A/B 中布局增量未建立（exact 254.672s vs fresh base 270.1s）。不默认启用，保留为研究负结果 |
| Q06 MLP Fusion | `NO_GO_LOW_ROI` | gate/up 已融合；SwiGLU elementwise ~0.9%，custom epilogue 风险/收益不成立 |
| Q07 KV Cache/Residency | `NO_GO_NO_BOTTLENECK` | 原生精确 prefix cache 已在；cat <1%；24GB 属目标硬件任务 |
| Q08 其他 Backend | `PARTIAL` | CK attention 历史 LPIPS 失败（Tier R）；HIP Graph 上限 <1%；未重开 |
| Q09 组合 | 只有 Q02 EXACT 一个合格候选；A7=A1 | 不累加未获准收益 |
| Q10 品质 | EXACT（已测点）；HUMAN_REVIEW_PENDING | 见质量报告 |
| Q11 RX 7900 XTX | `TARGET_HARDWARE_PENDING` | 24GB 真机不可用；脚本已交付 |
| Q12 稳定性 | 30 条混合请求 + 16h 见稳定性报告 | 16h `PRODUCT_LONG_WINDOW_PENDING` |

---

## 8. 品质准入

- 所有已测最终图像解码像素逐位一致。
- 全 DiT 轨迹（1024²/24）逐位一致。
- 未使用 PNG 文件字节做品质证据；已证明 PNG 元数据会造成文件 SHA 不同而
  像素相同。
- 人工盲测：已生成包，状态 `HUMAN_REVIEW_PENDING`；已测点两臂像素相同，
  人工在这些点上不可分辨。
- 编辑语义、文字 OCR 的非一致候选统计：未完成，不声称。

---

## 9. 技术转移

- 交付目录：`delivery/qir-kernel-2.0/`
- 研究目录：`reports/qir-kernel-2.0/`、`bench/results/qir-kernel-2.0/`、
  `campaign/qir-kernel-2.0/`
- 安装/复验/回滚：`scripts/install.sh`、`scripts/health_check.py`、
  `scripts/reproduce.sh`、`scripts/qualify_w7900_linux.sh`、
  `scripts/rollback.sh`
- 目标硬件：`scripts/qualify_rx7900xtx_linux.sh`（无真机时只写
  `TARGET_HARDWARE_PENDING`，不填 PASS）
- PR/commit/CI：见 `campaign/qir-kernel-2.0/GITHUB_DELIVERY_STATE.json`
  （Research PR #13，Delivery Draft PR #14；CPU CI 成功，GPU 手动门禁未运行）

---

## 10. Claim-to-Evidence

见 `reports/qir-kernel-2.0/CLAIM_EVIDENCE_MATRIX.csv`。每条性能/品质声明都
绑定 run_id、commit、源码路径、原始证据路径与 SHA256。

---

## 11. 剩余风险（明确披露）

1. 参考基线不是产品 F0；F0 真实百分比未建立。
2. RX 7900 XTX 24GB 未物理验证；W7900 不能代理。
3. 40 步只测了 1024²；高分辨率 40 步、2048×1536 独立点未跑。
4. 原生编辑、F0 编辑分支未集成/未物理验证。
5. 人工盲测、16h 长稳、扩展质量集未完成。
6. 产品源码不可访问；没有真实 Runtime patch。
7. 未测 GPU 能耗/精确峰值（sampled VRAM only）。

---

## 12. 最终状态

- `RESEARCH_COMPLETED`（有界）
- `W7900_QUALIFIED`（参考 SDPA 基线，EXACT 已测点）
- `PRODUCT_HARDWARE_PENDING`（RX 7900 XTX）
- `PRODUCT_INTEGRATION_PENDING`（真实 Runtime/F0）
- `PRODUCT_ADMITTED`: `NOT_ESTABLISHED`

完整机器可读判决见 `FINAL_VERDICT.json`。
