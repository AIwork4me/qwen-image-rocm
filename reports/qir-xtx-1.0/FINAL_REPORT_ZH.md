# MISSION QIR-XTX-1.0 最终科研报告

**五大科研目标中，O1 只完成了 Windows 侧 18/18 形状的真实资格（WSL2 侧 0/18，WSL 未安装），O2 得到四项可信负结果与一项算子级正结果，O3 证明 2048² BF16 40 步可在 24GB RX 7900 XTX 上跑完（355.5 s）但未达 22 GiB 且发生 4.37 GiB 系统内存溢出，O4 因缺少第二个平台而完全阻塞，O5 交付了可运行但未在 Linux 验收的工程包；Windows Native 与 WSL2 之间不存在可比较的实际优势结论；唯一新的无损正结果是 VAE Conv3d→Conv2d 算子级位级一致 1.64×；孟总现在可以集成的是数值判定器、运行时护栏、18 形状基线与该 VAE 算子（须整段 VAE 验收），不能集成任何加速 Profile。**

- 任务：QIR-XTX-1.0 ｜ 日期：2026-12-10 ｜ 基线 commit：`ddaf4b7c`
- 硬件：AMD Radeon RX 7900 XTX，PCI `1002:744c`，gfx1100，25,753,026,560 B（23.98 GiB）
- 实际软件：Windows Native，ROCm **7.14.1**，HIP 7.14.60850，rocBLAS 5.5.0，MIOpen 3.5.2，torch 2.12.0+rocm7.14.1，ComfyUI 0.43.0
- 契约要求但缺失：ROCm 10.2、WSL2、Native Linux

---

## A. 五大目标完成度

| Objective | Native (Windows, ROCm 7.14.1) | WSL2 | Final Verdict | Evidence |
|---|---|---|---|---|
| O1 36 GEMM 槽位 | 18/18 执行，0 个 EXACT 加速 | 0/18（BLOCKED） | 18/36 执行，0 加速 | `campaign/.../X03/` |
| O2 新机会 | Origami 不可验证；NN 慢 25%；Attention 融合后端不可用；Fused QKV 拒绝；VAE Conv2D 算子级成立 | 无 | 4 负 + 1 算子级正 | X04/X05/X06/X08 |
| O3 24GB BF16 | 2048²/40 完成 355.5 s；峰值 22.46 GiB + 4.37 GiB 溢出 | 无 | 可运行，未达 22 GiB | X01/X07 |
| O4 跨平台 | 无法比较 | 无 | BLOCKED | `cross_platform/` |
| O5 Linux 转移 | 工程包 + 护栏 + Runbook | 无 | 未在 Linux 验收 | `delivery/qir-xtx-1.0/` |

机器可读结论见 `reports/qir-xtx-1.0/FINAL_VERDICT.json`。

## B. 环境身份

| 项目 | 实测 |
|---|---|
| GPU | RX 7900 XTX，gfx1100，48 CU，L2 6 MiB，VRAM 23.98 GiB |
| 驱动 | 32.0.32029.2010（Adrenalin 26.11.2） |
| DXGI LUID | `00000000-0001285c`（运行期计数器观测到的适配器） |
| HIP | 7.14.60850（`amdhip64_7.dll` SHA-256 `1c7bad4e…`） |
| rocBLAS | 5.5.0（`rocblas.dll` SHA-256 `5a912880…`） |
| MIOpen | 3.5.2（DLL SHA-256 `e97891df…`） |
| PyTorch | 2.12.0+rocm7.14.1，Python 3.12.16 |
| WSL | **未安装**（`wsl --status` exit 50，无 Lxss 键） |

**软件栈差异：** 契约要求 ROCm 10.2（rocBLAS 5.8.0 / hipBLASLt 1.5.0 / MIOpen 3.6.2 / HIP 7.17.0）；实机为 7.14.1。本轮所有结论仅对 7.14.1 成立。

## C. 36 个 GEMM 资格槽位

全部 36 行见 `reports/qir-xtx-1.0/GEMM_36_SLOT_QUALIFICATION_MATRIX.csv`。摘要（单位 ms，Stock=hipBLASLt TN）：

| Shape (M×N×K) | Native Stock | Native Best EXACT | WSL2 Stock | WSL2 Best | EXACT |
|---|---:|---|---|---|---|
| 4096×4096×4096 | 1.540 | 无 | NOT_EXECUTED | — | 否 |
| 4096×24576×4096 | 8.993 | 无 | NOT_EXECUTED | — | 否 |
| 4096×4096×12288 | 4.680 | 无 | NOT_EXECUTED | — | 否 |
| 6912×4096×4096 | 2.531 | 无 | NOT_EXECUTED | — | 否 |
| 6912×24576×4096 | 15.157 | 无 | NOT_EXECUTED | — | 否 |
| 6912×4096×12288 | 7.447 | 无 | NOT_EXECUTED | — | 否 |
| 8160×4096×4096 | 3.048 | 无 | NOT_EXECUTED | — | 否 |
| 8160×24576×4096 | 17.448 | 无 | NOT_EXECUTED | — | 否 |
| 8160×4096×12288 | 8.926 | 无 | NOT_EXECUTED | — | 否 |
| 12288×4096×4096 | 4.471 | 无 | NOT_EXECUTED | — | 否 |
| 12288×24576×4096 | 26.309 | 无 | NOT_EXECUTED | — | 否 |
| 12288×4096×12288 | 13.476 | 无 | NOT_EXECUTED | — | 否 |
| 16384×4096×4096 | 5.915 | 无 | NOT_EXECUTED | — | 否 |
| 16384×24576×4096 | 35.974 | 无 | NOT_EXECUTED | — | 否 |
| 16384×4096×12288 | 17.989 | 无 | NOT_EXECUTED | — | 否 |
| 16512×4096×4096 | 6.125 | 无 | NOT_EXECUTED | — | 否 |
| 16512×24576×4096 | 36.704 | 无 | NOT_EXECUTED | — | 否 |
| 16512×4096×12288 | 18.106 | 无 | NOT_EXECUTED | — | 否 |

要点：
- Stock 吞吐 88.1–94.2 TFLOPS。
- 预转置 NN 几何均值 **0.751×**（更慢），0/18 位级一致。
- **rocBLAS BF16 `rocblas_gemm_ex` 返回 rc=2 not_implemented**，f32 对照 rc=0；因此本平台无法做 rocBLAS 显式 solution 竞争。
- `preferred_blas_library` 在 Windows 被忽略（PyTorch 官方 warning），无法在库级 A/B。
- 历史 Shape 8160/12288 的"异常"未复现为算法退化：同 API 下两者均落在 88–94 TFLOPS 区间。

## D. ROCm 10.2 新机会逐项回答

| 问题 | 回答 | 证据 |
|---|---|---|
| Origami 是否实际可用？ | **不可验证**。Windows 7.14.1 无 Origami 选择日志；rocBLAS BF16 不可用；无法证明其参与选择 | X03/X05 |
| NN Layout 是否获得 EXACT 收益？ | **否**。0/18 位级一致，且慢 25% | X03 |
| hipBLASLt 是否超过最佳 rocBLAS？ | **无法比较**。本平台 BF16 rocBLAS 不可执行，hipBLASLt 是唯一路径 | X00 |
| Attention 是否存在性能问题？ | **是，且是硬故障**。FLASH/EFFICIENT → hipErrorInvalidValue；CUDNN 无 kernel；仅 MATH 可用 | X04 |
| 哪些候选保持位级一致？ | 仅 VAE Conv3d→Conv2d（tk=1）；GEMM/QKV/Attention 均无 | X04/X06/X08 |
| VAE 特化是否仍有效？ | **算子级有效**：1.64×、位级一致；整段 VAE 未验收 | X06 |
| BF16 Fused QKV 是否成立？ | **否**。K/V 不位级一致；1.00–1.10×；+3.22 GB | X08 |

补充：AOTriton v2 DLL 与 images 均存在，但设置 `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` 不改变失败结果。官方 10.2 Release Notes 只提到 RX 7900 的 ComfyUI **性能**回退，并非正确性缺陷；本轮发现的是 7.14.1 Windows 上的**执行失败**，二者不是同一问题。

## E. 24GB BF16 可行性

| Resolution | Steps | Native Peak | WSL2 Peak | Quality | Status |
|---|---:|---:|---|---|---|
| 1024² | 24 | 22.42 GiB (+2.88–4.73 共享) | — | 同配置 PNG 一致 | 可运行 |
| 1920×1088 | 40 | NOT_ESTABLISHED | — | PNG 已生成 | 可运行 135.4 s |
| 2048² | 24 | 22.42 GiB (+4.69 共享) | — | PNG 已生成 | 可运行 223.2 s |
| 2048² | 40 | **22.46 GiB (+4.37 共享)** | — | PNG 已生成 | 可运行 **355.5 s** |

回答：
- 2048²/40 **完成**。
- 最低实测采样峰值 22.42 GiB（1024²/24），但该峰值与分辨率无关，说明峰值由加载期主导；**采样期峰值未单独归因**。
- **22 GiB 目标未达成**（22.42–22.46 > 22）。
- **发生系统内存迁移**：共享内存峰值 2.88–4.73 GiB。
- Weight reload 代价：1 GiB = 42.4 ms；13.25 GB DiT ≈ 0.55 s。
- 连续请求：7 次成功、0 失败；同配置 2 次 PNG 字节一致；改驻留策略像素改变。
- 最佳 Memory Pareto：仅 Stock；三个产品 Profile 全部 disabled。

## F. 全模型性能

| Resolution | Steps | Native Stock | Native BEST | WSL2 Stock | WSL2 BEST |
|---|---:|---:|---|---|---|
| 1024² | 24 | 58.9 / 60.3 s | = Stock | NOT_EXECUTED | — |
| 1920×1088 | 40 | 135.4 s | = Stock | NOT_EXECUTED | — |
| 2048² | 24 | 223.2 s | = Stock | NOT_EXECUTED | — |
| 2048² | 40 | 355.5 s | = Stock | NOT_EXECUTED | — |

两个平台各自的优化收益：**均为 0%**（无合格候选）。不存在 Stock OOM 的配置；所有目标配置均运行成功。

## G. 跨平台 RCA

**完全阻塞。** `wsl --status` exit 50；无 Lxss 键；无 `/dev/dxg`；无 Linux 主机。

已确认（Windows 侧）：
- GEMM 后端唯一性（rocBLAS BF16 不可用）。
- Attention 融合后端不可执行。
- WDDM 下 `mem_get_info`/ComfyUI `vram_free` 不可作为物理占用依据。
- 进程级计数器可稳定归因。
- 同配置确定性、跨驻留策略非确定性。

未确认：虚拟化开销、WDDM vs amdgpu、跨平台数值差异、文件系统 I/O 影响、时钟/温度影响——全部 `NOT_ESTABLISHED`，不做任何归因。

## H. 科研贡献

- **可形成 AMD 内部技术分享**：Windows ROCm 7.14.1 上 BF16 rocBLAS not_implemented 与 AOTriton SDPA 失败的组合，导致 BF16 生态实际只剩 hipBLASLt + MATH attention。
- **可形成上游最小复现**：`sdpa_kernel(FLASH)` 在 1×4×128×64 即失败；hipBLASLt 对 `m=n=12288,k=128` bmm 返回 NOT_SUPPORTED。
- **可形成 Kernel 优化 PR**：暂无（本轮无合格 kernel 候选）。
- **需要数学库团队调查**：rocBLAS BF16 gemm_ex rc=2；hipBLASLt bmm 形状覆盖缺口。
- **有价值的负结果**：NN 布局、Fused QKV、融合 attention、22 GiB 目标。

## I. Linux 技术转移

- 可直接迁移：数学契约、18 形状注册表、判定器、Benchmark 协议、VAE 特化与护栏、显存归因方法。
- 需重新验收：Solution ID、Algorithm、Code Object、Attention 后端、Profile、派发 Oracle。
- 已有 Linux Runtime：无（本轮未在 Linux 运行）。
- WSL2 预验收：无（WSL 缺失）。
- Native Linux 未完成门禁：全部。
- 孟总使用方法：`delivery/qir-xtx-1.0/00_README_CN.md`；当前只应使用基线与护栏，不应启用任何 Profile。

## J. GitHub

- 分支：`mission/qir-xtx-1.0-dual-track-rocm102`
- Research PR 与 Delivery PR：见文末（由本轮创建）。
- 证据：`campaign/qir-xtx-1.0/`、`docs/qir-xtx-1.0/research/`、`reports/qir-xtx-1.0/`
- 交付：`delivery/qir-xtx-1.0/`（含 `ARTIFACT_MANIFEST.json`）

## K. 剩余工作（只基于本轮证据）

1. 在 Native Linux + ROCm 10.2 上执行 `08_NATIVE_LINUX_QUALIFICATION_CN.md`。
2. 复验 AOTriton SDPA 是否在 Linux 10.2 可用；若可用，重开 X04。
3. 复验 rocBLAS BF16 是否在 Linux 10.2 恢复；若恢复，重开 X03 显式 solution。
4. VAE 整段 decoder 逐阶段哈希与 RGBA/Alpha 验收。
5. 文本编码器驻留策略（峰值主导项）与 22 GiB 目标。
6. 全轨迹逐 tensor 哈希基建。
7. F0 / Editing / OpenVINO TE / OCR / 16h 稳定性 / 产品负责人验收。
