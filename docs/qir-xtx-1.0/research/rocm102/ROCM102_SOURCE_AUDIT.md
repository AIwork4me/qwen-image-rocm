# ROCm 10.2 官方来源审计 — QIR-XTX-1.0

- 审计时间：2026-12-10（Asia/Shanghai）。
- 来源范围：仅限 rocm.docs.amd.com、github.com/ROCm、rocm.blogs.amd.com；AMD 官方制品库 stable.repo.amd.com 仅用于核对安装页面已给出的 URL 是否存在。
- 本机状态：**无 GPU 访问权，未运行任何 GPU 代码，未安装任何软件包**。本文所有“支持/性能/可用”表述均为 AMD 官方文档的声明（official claim），不是本机实测结论。
- 配套机器可读清单：`ROCM102_OFFICIAL_SOURCE_REGISTRY.json`（34 条 claim）。

---

## 0. 结论速览

1. **ROCm 10.2 存在**：正式名称为 ROCm Core SDK 10.2.0，release notes 日期 2026-11-18，版本化文档站点 /en/docs-10.2.0/ 可访问。
2. **gfx1100 / RX 7900 XTX 在 10.2.0 支持列表内**，且兼容矩阵对 Radeon 家族同时提供 Windows 11 25H2 与 WSL2 两种操作系统选项。
3. **Windows 原生受支持**（Windows 11 25H2 + Adrenalin 26.11.2），10.2.0 安装页给出的 Windows 原生方式只有 **pip** 与 **Tarball** 两种；未给出 HIP SDK 10.2。
4. **WSL2 受支持但被明确标注为 Technology Preview**，且明确不支持 profiling / GPU debugging / KFD 相关工具。
5. **hipBLASLt 1.5.0 发布说明确有 gfx1100 bf16 NN + Origami 的性能条目**，但只有定性一句话：没有百分比、没有 Origami 版本号、没有测试条件。

---

## 1. 发布与文档版本

| 事实 | 值 | 来源 |
|---|---|---|
| 产品名 | ROCm Core SDK 10.2.0 | https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html |
| Release notes 日期 | 2026-11-18 | 同上（正文首行） |
| 适用范围声明 | “Applies to Linux and Windows” | 同上 |
| 版本化文档集 | /en/docs-10.2.0/（落地页写 “ROCm 10.2.0 compatibility”） | https://rocm.docs.amd.com/en/docs-10.2.0/ |
| TheRock release tag | therock-10.2，published 2026-11-18T10:12:48Z，tag commit 9a27442c51d1857d642a0990bdd5de19a55226aa | https://github.com/ROCm/TheRock/releases/tag/therock-10.2 |
| 官方博客日期 | November 18, 2026 | https://rocm.blogs.amd.com/ecosystems-and-partners/rocm-10.2-blog/README.html |
| 上一版本参照 | 10.1.0 = 2026-10-05，10.0.0 = 2026-08-26 | https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html |

说明：兼容矩阵页面自身印的日期是 2026-08-26（早于 10.2.0 发布日），安装页 /en/latest/install/rocm.html 不印日期。这两处日期**不用于**推断发布日；发布日以上表 release notes 与 TheRock tag 为准。

---

## 2. 组件版本表（ROCm 10.2.0）

| 组件 | 版本 | 证据类型 | 来源 |
|---|---|---|---|
| HIP runtime | 7.17.0（自 7.16.0） | OFFICIAL_DOC | release notes, #rocm-core-sdk-components |
| rocBLAS | 5.8.0（自 5.7.0） | OFFICIAL_DOC | 同上 |
| hipBLASLt | 1.5.0（自 1.4.1） | OFFICIAL_DOC | 同上 |
| MIOpen | 3.6.2（自 3.6.1） | OFFICIAL_DOC | 同上 |
| TensileLite（hipBLASLt 侧） | 5.0.0 | OFFICIAL_SOURCE_CODE | rocm-libraries@8faffed…，projects/hipblaslt/tensilelite/pyproject.toml（name=tensile, version=5.0.0） |
| Tensile（rocBLAS 侧） | 4.49.0 | OFFICIAL_SOURCE_CODE | rocm-libraries@8faffed…，shared/tensile/Tensile/__init__.py（__version__） |
| Origami | 1.0.0 | OFFICIAL_SOURCE_CODE | rocm-libraries@8faffed…，shared/origami/CMakeLists.txt（project(Origami VERSION 1.0.0)） |
| AOTriton | **NOT_VERIFIED** | UNVERIFIED | 见 §8 |
| PyTorch | 2.15.0（兼容表另列 2.14.0 / 2.13.0） | OFFICIAL_DOC | release notes “AI inference and frameworks” |

源码型版本号统一取自 therock-10.2 所 pin 的 rocm-libraries 提交 `8faffed0f978198ccf6fcfbd57e8db6afc83f35f`。**ROCm 10.2.0 的发布说明里没有任何 Tensile / TensileLite / Origami 的版本号**；上表三个版本号来自源码，不是 AMD 的发布声明，引用时须区分。

---

## 3. 平台支持矩阵（针对 gfx1100 / Radeon RX 7900 XTX）

| 平台 | 10.2.0 状态 | 依据与备注 |
|---|---|---|
| **Windows 原生** | 支持。Windows 11 25H2；Windows 驱动 AMD Software: Adrenalin Edition 26.11.2 | 兼容矩阵 Radeon 段；RX 7900 XTX (gfx1100) 在设备列表内。Windows 路径**没有** Technology Preview 标注。 |
| **WSL2** | 支持，但**明确标注 Technology Preview**，且带已知问题 | 安装页 WSL2 段落；WSL2 发行版可选 Ubuntu 26.04.1 / 24.04.5 / 22.04.5 |
| **Linux 原生** | 支持。Ubuntu 26.04.1(GA 7.0) / 24.04.5(HWE 7.0) / 22.04.5(HWE 6.8)；RHEL 10.3(6.12.0-264) / 9.9(5.14.0-741)；amdgpu 驱动 31.70.0 / 31.60.0 | 兼容矩阵 |

WSL2 明确不支持的能力（原文）：“The following are not supported on WSL2 in ROCm 10.2.0: Profiling … GPU debugging — rocgdb and rocm-debug-agent require the KFD debug interface, which WSL2 does not provide … KFD-dependent tooling”。

Technology Preview 原文（安装页，WSL2 段）：“WSL2 support in ROCm 10.2.0 is a Technology Preview and has known issues that will be addressed in future releases.”

---

## 4. 安装可行性（文档口径 + 制品存在性核对）

### 4.1 Windows 原生

10.2.0 安装页的方法矩阵中，Windows 只有 **pip** 与 **Tarball**（amdgpu-install 与 Runfile 均为 Linux）。

pip（gfx1100，页面原文命令）：

    python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx1100]==10.2.0"

Tarball（gfx110X，Windows）：

    https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx110X-all-10.2.0.tar.gz

说明：Tarball 文件名前缀 therock-dist 表明它是 TheRock 构建产物，**不是** HIP SDK 安装器。

### 4.2 HIP SDK 的现状（重要）

HIP SDK for Windows 文档集当前版本为 **7.2.0**（2026-07-31），其 “joint release” 表止于 ROCm 7.2.0；10.2.0 安装页也没有 Windows HIP SDK 选项。因此“HIP SDK 10.2 for Windows”记为 **NOT_VERIFIED**（无法从官方页面证明其存在，也无法证明其不存在）。

### 4.3 WSL2

    sudo amdgpu-install --usecase=rocm,graphics --gfxversion=auto        # Radeon
    sudo amdgpu-install --usecase=rocm --gfxversion=auto --no-dkms       # Ryzen APU（用 inbox 驱动）

Ryzen APU 另需 OEM kernel：sudo apt install linux-oem-24.04d。

### 4.4 Linux

Runfile：https://stable.repo.amd.com/rocm/core/linux-installers/rocm-installer-10.2.0-5.run ；包管理器仓库示例：https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/ 。

### 4.5 PyTorch 轮子

AMD 官方 wheel 索引中存在 gfx1100 的 Windows 轮子：amd_torch_device_gfx1100-2.15.0+rocm10.2.0-cp312-cp312-win_amd64.whl（同索引还有 cp311/cp313/cp314 的 win_amd64 与 linux_x86_64 版本）：

    https://stable.repo.amd.com/rocm/whl-next/amd-torch-device-gfx1100/

### 4.6 制品存在性核对（只做 HTTP HEAD / 列目录，未下载、未安装、未执行）

| 制品 | HTTP | 大小 |
|---|---|---|
| therock-dist-windows-gfx110X-all-10.2.0.tar.gz | 200 | 2,879,630,240 B |
| rocm-installer-10.2.0-5.run | 200 | 7,240,050,832 B |
| whl-next/rocm/ 索引 | 200 | 含 rocm-10.2.0.tar.gz |

---

## 5. gfx1100 BF16 hipBLASLt “NN” / Origami：发布说明原文

来源：ROCm 10.2.0 release notes → hipBLASLt (1.5.0) → Optimized，锚点 #hipblaslt-1-5-0。

> Improved fp16 and bf16 NN GEMM performance on gfx1100 and fp8, bf8, and int8 TN GEMM performance on gfx1201 with Origami libraries.

> Added tuned Origami libraries for CGEMM, ZGEMM, and int8 GEMMs on gfx950.

URL：https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html#hipblaslt-1-5-0

**边界（必须写进结论）**：

- 这是 10.2.0 发布说明中**唯一**一处 gfx1100 性能声明，也是**唯一**一次出现 Origami。
- 它只声明“性能改进”，**没有**给出任何百分比、绝对吞吐、benchmark 名称、M/N/K 形状、dtype 组合（是否含 BF16 输出）、Origami 版本号或测试环境。
- 因此它可以支持“AMD 声称在 gfx1100 上用 Origami 改善了 fp16/bf16 NN GEMM”，**不能**支持任何“具体提升多少 / 是否达到某阈值”的结论。

另有一条相关但易被误读的条目（#rocblas-5-8-0）：10.2.0 把 hipBLASLt 变成 **gfx950**（除 real f32_r）与 **gfx942** 的默认 GEMM 后端；**发布说明没有对 gfx1100 做同样的默认切换声明**。gfx1100 上 rocBLAS 是否默认走 hipBLASLt，官方文档未说明（记为 NOT_VERIFIED）。

---

## 6. AOTriton / SDPA 在 RX 7900（gfx1100）的已知问题

### 6.1 ROCm 10.2.0：AOTriton 后端在 RX 7900 系列上性能偏低（性能问题，非正确性问题）

> ComfyUI-based AI workloads using the AOTriton backend might show lower performance on some AMD Radeon GPUs and Ryzen APUs, such as AMD Radeon RX 7900 series GPUs and Ryzen AI Max 300 Series (gfx1151) APUs. As a workaround, ComfyUI users can use an alternative attention backend, for example --use-flash-attention.

URL：https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html#comfyui-workloads-might-show-lower-performance-on-some-amd-radeon-gpus-and-ryzen-apus

跟踪 issue：https://github.com/ROCm/TheRock/issues/10098（OPEN，创建于 2026-11-18T22:08:47Z）

### 6.2 ROCm 10.2.0：WSL2 + Ryzen APU 的 illegal memory access（**不含 gfx1100**）

> AI workloads running under WSL2 with ROCm 10.2.0 on AMD Ryzen APUs (gfx1150, gfx1151, gfx1152, gfx1103, and gfx1153) might fail with an illegal memory access error.

URL：https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html#ai-workloads-might-fail-with-an-illegal-memory-access-error-on-amd-ryzen-apus-under-wsl2

跟踪 issue：https://github.com/ROCm/TheRock/issues/10097（OPEN）。受影响列表为 gfx1150/1151/1152/1103/1153，**gfx1100 不在其中**。任何把该问题套到 RX 7900 XTX 的做法都是错误的。

### 6.3 ROCm 10.0 / 10.1：AOTriton 0.13b 的 flash-attention backward 选择问题（gfx950，非 gfx1100）

> The regression was caused by AOTriton 0.13b selecting a suboptimal flash-attention backward kernel instead of the faster 3-kernel split implementation used in AOTriton 0.11.2b.（ROCm 10.1.0 resolved issues）

URL：https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html ；10.0.0 同源表述：https://rocm.docs.amd.com/en/docs-10.0.0/about/release-notes.html

### 6.4 AMD 官方博客：SDPA 默认走 AOTriton，CK 路径不在 RDNA 上支持

> Both Flash Attention and Memory Efficient Attention dispatch to the same ROCm kernel library, which is AOTriton by default or CK if TORCH_ROCM_FA_PREFER_CK=1 …

> Currently, CK PyTorch cross attention is not supported for RDNA architectures.

URL：https://rocm.blogs.amd.com/software-tools-optimization/comfyui-fa-backends/README.html （2026-07-20）。该文同时在 Navi31（=gfx1100）、Navi48、Strix-Halo 上评测，并说明其 CK-SDPA 用的是 “internal experimental build of PyTorch 2.10”，且 “not officially supported on RDNA architectures”。

### 6.5 结论边界

- 官方文档中关于“gfx1100 + AOTriton”的**唯一直接陈述**是 6.1 的**性能**问题（且限定 ComfyUI 场景）。
- 官方文档中**没有**任何 gfx1100 的 SDPA/AOTriton **正确性**缺陷记录。因此“RX 7900 上 SDPA 结果错误”这类说法目前**无官方依据**，应记为 NOT_VERIFIED。
- 6.2 的 WSL2 崩溃问题明确只列 Ryzen APU，不能外推到 gfx1100。

---

## 7. 官方声明 vs 本机实测（严格分离）

| 项目 | 官方声明（official claim） | 本机实测（physical verification） |
|---|---|---|
| ROCm 10.2.0 存在与发布日期 | 有（2026-11-18） | 未做（仅网络核对页面可达） |
| gfx1100 在支持列表内 | 有 | **未做**：本机无 GPU，未运行 rocminfo / hipInfo |
| Windows 原生可用 | 有（Windows 11 25H2 + Adrenalin 26.11.2） | **未做**：未安装、未加载驱动、未编译 |
| WSL2 可用 | 有，但 Technology Preview | **未做**：未创建 WSL2 环境 |
| hipBLASLt 1.5.0 gfx1100 bf16 NN + Origami 性能改进 | 有（定性一句话） | **未做**：未跑 hipblaslt-bench，无任何实测 TFLOPS |
| AOTriton 在 RX 7900 上性能偏低 | 有（仅 ComfyUI 场景） | **未做** |
| PyTorch 2.15.0 + ROCm 10.2.0 Windows 轮子存在 | 有（索引中可见文件） | **未做**：未下载、未 import torch |

**明确声明：本审计不包含任何“已在 RX 7900 XTX 上验证通过”的结论。** 所有矩阵中的“支持”均为文档口径；如需物理结论，必须在有 gfx1100 的机器上另行执行并单独记录（rocminfo、hipInfo、hipblaslt-bench、torch.matmul、SDPA 数值比对等）。

---

## 8. NOT_VERIFIED 清单（含原因）

| # | 事实 | 状态 | 原因 |
|---|---|---|---|
| 1 | ROCm 10.2.0 所带 AOTriton 版本号 | NOT_VERIFIED | 10.2.0 文档、组件表、TheRock 11 个 submodule 均未给出；AOTriton 在 10.2.0 说明中只作为已知问题的后端名出现 |
| 2 | HIP SDK 10.2 for Windows 是否存在 | NOT_VERIFIED | HIP SDK 文档停留在 7.2.0，10.2.0 安装页 Windows 只列 pip/Tarball；“不存在”同样无法由官方页面证明 |
| 3 | Tensile / TensileLite / Origami 的“官方发布版本号” | 仅源码可得 | 发布说明只写组件名不写版本；表中的 5.0.0 / 4.49.0 / 1.0.0 来自 pinned 源码，属 OFFICIAL_SOURCE_CODE 而非发布声明 |
| 4 | gfx1100 上 rocBLAS 是否默认使用 hipBLASLt | NOT_VERIFIED | 10.2.0 只声明 gfx950/gfx942 的默认切换，未提 gfx1100 |
| 5 | 任何 gfx1100 BF16 NN 的具体性能数字 | NOT_VERIFIED | 发布说明无百分比、无 benchmark 细节 |
| 6 | RX 7900 上 SDPA/AOTriton 的正确性缺陷 | NOT_VERIFIED | 官方文档无此记录（仅有 ComfyUI 性能条目） |
| 7 | 安装页 / docs-10.2.0 落地页的发布日期 | NOT_VERIFIED | 页面未印日期 |

---

## 9. 对 QIR-XTX-1.0 最关键的 5 条

1. **10.2.0 确实存在且覆盖 gfx1100**：RX 7900 XTX 在 10.2.0 硬件支持表内 → https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html#amd-hardware-support
2. **Windows 原生是正式支持路径（非 Technology Preview），但走 pip/Tarball，不走 HIP SDK**：Windows 11 25H2 + Adrenalin 26.11.2 → https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html ；安装方式 → https://rocm.docs.amd.com/en/latest/install/rocm.html
3. **WSL2 是 Technology Preview**，且 profiling/GPU 调试不可用 → https://rocm.docs.amd.com/en/latest/install/rocm.html
4. **hipBLASLt 1.5.0 的 gfx1100 bf16 NN + Origami 改进是“定性声明”**，不可当作已验证性能 → https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html#hipblaslt-1-5-0
5. **gfx1100 唯一的官方 AOTriton 问题是 ComfyUI 场景性能偏低**（issue #10098），WSL2 崩溃问题只涉及 Ryzen APU（issue #10097）→ https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html#comfyui-workloads-might-show-lower-performance-on-some-amd-radeon-gpus-and-ryzen-apus

---

## 10. 引用清单

- ROCm 10.2.0 release notes — https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html
- ROCm 10.2.0 文档落地页 — https://rocm.docs.amd.com/en/docs-10.2.0/
- ROCm 10.2.0 安装页 — https://rocm.docs.amd.com/en/latest/install/rocm.html
- ROCm 10.2.0 兼容矩阵 — https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html
- ROCm 10.2.0 博客 — https://rocm.blogs.amd.com/ecosystems-and-partners/rocm-10.2-blog/README.html
- ComfyUI attention 后端博客（2026-07-20）— https://rocm.blogs.amd.com/software-tools-optimization/comfyui-fa-backends/README.html
- ROCm 10.1.0 release notes — https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html
- ROCm 10.0.0 release notes — https://rocm.docs.amd.com/en/docs-10.0.0/about/release-notes.html
- TheRock release therock-10.2 — https://github.com/ROCm/TheRock/releases/tag/therock-10.2
- rocm-libraries @ therock-10.2 pin — https://github.com/ROCm/rocm-libraries/tree/8faffed0f978198ccf6fcfbd57e8db6afc83f35f
- TheRock issue #10098 — https://github.com/ROCm/TheRock/issues/10098
- TheRock issue #10097 — https://github.com/ROCm/TheRock/issues/10097
- HIP SDK for Windows 版本对照 — https://rocm.docs.amd.com/projects/install-on-windows/en/latest/about/release-versioning.html
- HIP SDK for Windows 7.2.0 release notes — https://rocm.docs.amd.com/projects/install-on-windows/en/latest/about/releasenotes.html
