# SOURCE_EVIDENCE_INDEX — 输入证据索引（QIR-BF16-1.1）

本文件登记本任务引用的全部外部输入资料的来源、可访问性、环境口径与使用限制。
规则：Windows 数据仅用于历史热点分析；禁止将历史数据当作当前 WSL2/Native Linux 基线。

## A. 孟总七份实测资料（任务书 §4.2）

| # | 文件名 | 本机可访问性 | 可用内容 | 环境口径 | 使用限制 |
|---|---|---|---|---|---|
| 00 | 00-目录与测量范围.md | **NOT_ACCESSIBLE**（全盘搜索未命中，含内容指纹 8.298/17.4883/628.466 等） | — | — | 不得虚构 |
| 01 | 01-Windows-DiT分项.md | NOT_ACCESSIBLE | — | Windows | — |
| 02 | 02-Windows-SDPA与GEMM.md | NOT_ACCESSIBLE | — | Windows | — |
| 03 | 03-Windows-EX35缓存微基准原文.md | NOT_ACCESSIBLE | — | Windows | 仅作显存压力研究线索（任务书 §17） |
| 04 | 04-Ubuntu-U05事件计时原表.md | NOT_ACCESSIBLE | — | Ubuntu (历史 ROCm) | — |
| 05 | 05-Ubuntu-注意力Event明细.md | NOT_ACCESSIBLE | 任务书 §5.1 表（1024²/1920×1088/2048×1536/2752×1536 的 SDPA/Contiguous/外置FA ms） | Ubuntu 历史 | 历史热点假设；当前基线必须重测 |
| 06 | 06-Ubuntu-GEMM与拷贝.md | NOT_ACCESSIBLE | 任务书 §5.2 表（M=8160,K=4096,N=24576 E1：r4A 17.4883ms / A'' 17.1785 / A' 17.3557 / B1 15.7706 / B2 17.4731；~94 TFLOPS）+ §5.3（单 Forward GEMM≈1.227s、FA≈0.584s）+ 256MiB Copy 9.4–9.6ms | Ubuntu 历史 | 同上；B1 涉及功耗工作点不计入软件优化 |

结论：七份资料以任务书内嵌表格为唯一可用形式；任何引用必须注明「任务书转引」。

## B. 孟总产品源码（任务书 §4.1）

| 仓库 | 历史证据版本 | 最新版核查 | 状态 |
|---|---|---|---|
| github.com/9zzg/moduoduo-Runtime-Image | 74b9cb36adb295304930b9ab1a37fd77f02f4acd | PENDING | github 限速 <50KB/s，待 codeload 拉取 |
| github.com/9zzg/Hardwear-Station-AMDTest | 4812977d0e2823c12fa88a316397e11e78ab7c3f | PENDING | 同上 |

F0 真实实现（qwen_f0.py / QwenImage21Cache / q21_target_fa）：不可访问。
B01 基线采用 **F0 等价配方**：ComfyUI 0.43.0 + `AITER_TRITON_ONLY=1` + `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` + `FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=FALSE`（任务书 §5.1 转引的产品配方），与真实 F0 的差异在 B01 报告中单列。

## C. 继承交付物（本仓库）

| 交付物 | 位置 | 环境口径 | 对本任务的可用性 |
|---|---|---|---|
| QIR-RADIANCE-1.0 | `deliverables/QIR-RADIANCE-1.0/` | ROCm 7.2.4 / WSL2 | Radiance 构建/许可/模型事实；补丁 0001 |
| QIR-RADIANCE-1.1 | `deliverables/QIR-RADIANCE-1.1/` | 同上 | WSL2 三补丁（0001/0002/0003）、运行机制、性能/品质数据（IQ8R）、18 项技术矩阵 |
| QIR-KERNEL-2.0 | `deliverables/QIR-KERNEL-2.0/` | 同上 | K03 归因、K04 数值、K05 显存根因、K07/K08 负面结论、K10 稳定性、W8A8 产品 kernel、PR #25 |
| QIR-KERNEL-2.0/2.1 交付树（W7900） | `Meng/work/qir/delivery/`（工作区，不入库） | ROCm 7.2.4 / W7900 / torch 2.10.0 | hip_event_profiler.py、记分板/消融脚本可复用；**W7900 调优 DB 禁止直接套用 XTX** |
| QIR-XTX-1.0/1.1 | `repo/campaign|reports/qir-xtx-1.1`、`repo/delivery/qir-xtx-1.0` | ROCm 10.2.0 / **Windows 原生** | 18-shape BF16 GEMM 基线（94.72 TFLOPS 中位）、10.2 SDK 身份验证法、Windows 侧缺陷记录（rocBLAS BF16 rc=2、SDPA hipErrorInvalidImage 根因） |

## D. 关键继承数字快照（均为历史口径，非本任务基线）

- Radiance IQ8R (7.2.4/WSL2)：1024²/25 = 23.87s hot p50；2048²/25 = 125.77s；对 ComfyUI int8 = 1.00×/0.91×/2.46×/2.06×（1024/2048 × 25/40）。
- ComfyUI int8 (7.2.4/WSL2)：1024²/25 hot 23.87s；2048²/25 hot 308.9s。
- ComfyUI **bf16**：无任何计时数据（C0 崩溃/阻断）→ 本任务 B01 的空白点。
- rocBLAS BF16 4096³ (7.2.4/WSL2)：94.39 TFLOPS；Windows 10.2 原生 18-shape 中位 94.72 TFLOPS。
- Radiance bf16 容器路径：引擎声称支持，gfx1100 从未运行过 → B02 验证项。

## E. 本任务新证据

- WSL 持久证据目录：`~/qir/bf16/evidence/`（JSONL 原子追加：benchmark_ledger / numerical_ledger / experiment_registry）
- 环境清单：B00 输出 `ROCM_10_2_ENVIRONMENT_MANIFEST.json` 等（待生成）
