# AQ01 — E0007/E0008 证据完整性审计（QIR-BF16-1.2-M2）

**日期**: 2026-12-12　**对象**: E0007（A7 v1 首验）、E0008（A7 v2 消融）　**原始数据**: 全部保留、零删改

## 1. 时间线重建（来自 ledger + 原始 JSONL，非汇报文本）

| 时刻 | 事件 | 证据 |
|---|---|---|
| 12:30:10 | E0007 第 1 次 EXP_BEGIN → **中止**：`triton_fa_probe.py:16 import bench` NameError | ledger EXP_FAIL；无性能样本落盘 |
| 12:31:06 | E0007 第 2 次 EXP_BEGIN → **有效**（wall 34.0s，rc=0） | E0007_result.json + triton_fa.jsonl 15 行 |
| 12:36:34 | E0008 第 1 次 EXP_BEGIN → **中止**：`name 'fa_v2' is not defined` | triton_fa_v2.jsonl 第 1–21 行（12:36:37–12:36:42） |
| 12:37:16 | E0008 第 2 次 EXP_BEGIN → **有效**（wall 69.1s，rc=0） | E0008_result.json + triton_fa_v2.jsonl 第 22–56 行 |

## 2. KV 标签错误的真实范围（重要更正）

**事实**（原始 JSONL 逐行核验）：

- **E0007 有效运行使用的是正确历史 KV**：`triton_fa.jsonl` 15 行全部为
  BDU 4096×**4340**、UPL 8160×**9001**、RLG 16512×**18428**（p50 = 6.08/24.51/110.39ms）。
- **L+244 错误 KV（UPL 8404、RLG 16756）只出现在 E0008 首次中止运行**的 3 条 perf_v1
  记录里（12:36:38–12:36:42，p50 = 6.52/24.84/108.24ms）——该批记录属中止运行，
  **本就不进入正式统计**。
- 因此 S06 报告中"E0007 的 RLG/UPL 性能标签 KV 应为 L+244"的更正注记**归因有误**：
  受污染的是 E0008 中止运行的 v1 复测行，不是 E0007 有效行。E0008 有效运行已用显式
  历史 KV 重测（v1 = 7.05/27.02/122.15ms）——此点原结论不变。

**结论**：不存在"用错误 KV 冒充历史工作点"进入正式结论的样本。v1 正式数字有两套
（E0007 有效、E0008 有效），均为历史 KV。

## 3. E0008 干净样本清单

见 `E0008_CLEAN_SAMPLE_MANIFEST.json`。要点：

- 56 行原始记录中，第 1–27 行（correctness_v2×6 错误行 + perf_v1×3 错误 KV 行 +
  perf_v2×18 错误行）属**中止运行，全部排除**；
- 第 28–56 行为有效运行：correctness_v2×6（全 2.20–2.21e-3 零 NaN）、perf_v1×3、
  perf_v2×18（6 配置 × 3 工作点，各 n=20 逐样本留档）、tail_correctness、summary PASS。

## 4. EXP_FAIL 事件全量分类（§3.2 强制澄清的实证基础）

账本 8 个 EXP_FAIL（class 字段沿用了 "CRASH" 字串，但按任务书 §3.2 分类学重新裁决）：

| 事件 | 现象 | §3.2 分类 |
|---|---|---|
| E0001 早期会话 rc=1（×2） | 冒烟脚本自身 bug | PROCESS_FAILURE（软件，良性） |
| E0002 ×4（`./load_test` 缺失） | hipcc 产物路径错误 | PROCESS_FAILURE（软件，良性） |
| E0004 timeout_sigterm | 冷调优超 14min 预算，监督器按设计熔断 | PROCESS_FAILURE（设计内超时，良性） |
| E0007 第 1 次（import bench NameError） | 探针脚本 bug | PROCESS_FAILURE（软件，良性） |
| E0008 第 1 次（fa_v2 NameError） | 探针脚本 bug | PROCESS_FAILURE（软件，良性） |

**零** COMPILE_RESOURCE_REJECTION / WORKGROUP_RESOURCE_REJECTION / NUMERICAL_FAILURE /
GPU_DEVICE_LOST / DRIVER_TIMEOUT / HOST_SYSTEM_FAILURE。

## 5. "stages=4 崩溃" 描述的裁决

历史传闻中"stages=4 崩溃"**没有任何证据支持**。实测事实（E0008 有效运行）：

- stages=4 正确性通过（rel_l2=2.21e-3，零 NaN，12:37:35 行）；
- stages=4 性能正常完成：RLG 277.26ms / UPL 64.98ms / BDU 16.37ms（vs stages=3 的
  71.01/16.43/4.17ms，劣化 3.9×）；
- worker rc=0，VRAM 正常恢复。

**正式分类：`PERFORMANCE_CLIFF`（资源压力型性能悬崖，非进程失败、非设备故障）。**
静态资源根因（VGPR/Spill/LDS）在 AQ05 以编译期分析闭环。按任务书 §3.2，
不再重新运行 stages=4 基准（已有样本 + 静态分析足够）。

## 6. 跨进程漂移发现（AQ03 的实证动机）

同为历史 KV、同配置 (128,64,8w,2s) 的 v1：

| 来源 | RLG2752 p50 | 备注 |
|---|---:|---|
| E0007 有效（12:31） | 110.39ms | E0007 进程 |
| E0008 有效（12:38） | 122.15ms | E0008 进程（v2 同批对照） |

漂移 +10.6%。E0008 批内 v1/v2 配对得出 1.72×；若跨实验比较则 1.55×。
**单批次消融的"1.72×"必须经 AQ03 独立进程统计复验确认置信区间**——本审计将其列为
最高优先验证项，而非既成事实。

## 7. 字段完整性核对（E0007/E0008 有效样本）

| 字段 | 状态 |
|---|---|
| Q/KV Length、Batch(=1)、Heads(=32)、Head Dim(=128)、Dtype(bf16) | ✓ 逐行在案 |
| Stride / Storage Offset | contiguous 输入由构造保证（mkb），无 offset 变体（AQ06 补） |
| Mask | 非因果无语义 mask（构造保证）；尾块边界掩码路径有专项 |
| Kernel Configuration | ✓（BM/BN/warps/stages 逐行） |
| Warmup / Measured | 3 / 20（bc.bench_fn，HIP Event 逐样本） |
| Worker Exit Code | 0（result.json） |
| Source Commit | 账本 source_commit 为空串（**缺口**：补录 07a2f89 于本报告） |

## 8. 裁决

```
AQ01_EVIDENCE_AUDIT = PASS
- 原始数据完整保留（含中止运行，零删改）
- KV 标签错误的实际范围已澄清（仅 E0008 中止运行内部，未污染正式结论）
- stages=4 正式归类 PERFORMANCE_CLIFF（无崩溃事件）
- E0001–E0008 零机器级事故（8 个 EXP_FAIL 全为良性软件错误）
- 补录 source_commit = 07a2f89（E0007/E0008 内核与探针在该提交已含）
```
