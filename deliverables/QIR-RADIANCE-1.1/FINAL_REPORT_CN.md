# QIR-RADIANCE-1.1 最终科研报告

日期：2026-12-11（Asia/Shanghai）
平台：Windows 11 + WSL2 3.0.5.0 + Ubuntu 24.04.3 + ROCm 7.2.4 + Radeon RX 7900 XTX（gfx1100，96 CU，24536 MiB）
结论：**WSL2 上真实 GPU 推理打通。Radiance 2.9.0 以 ROCr/HSA AQL 后端在 RX 7900 XTX 上完成 Qwen-Image 2.1 IQ8R 的 1024²/2048² 生成；Runtime 移植未改变数值结果；ComfyUI A/B 与全量品质评测未完成，按真实状态标注。**

---

## 0. 直接回答 18 问

1. **Radiance 如何绕过原生 Linux KFD 依赖？**
   不是“绕过”，而是把 KFD 从必需条件降级为可选服务。保留 HSA AQL 队列/包/信号（本就是公开 API），只把 KFD 专属的五类服务（`/dev/kfd`、event 等待、SDMA 队列、可用显存、DRM/topology）在缺失时替换为：轮询信号、copy kernel、测得的 VRAM 可写性、runtime 自己的分配失败。
2. **最终采用哪个 Backend？** ROCR/HSA AQL（Route A）。没有实现 HIP 提交后端，也没有实现 KFD 模拟器。
3. **WSL2 能否真实执行 AQL Queue？** 能。独立探针在 `hsa_queue_create` 的队列上 dispatch 了 64/256/1024 线程组、多 block 的 kernel，数值逐元素正确；引擎每图 8,668 次 dispatch（请求内；整会话 10,032）。
4. **libr3d / libgeneric 是否完整运行？** 是。libr3d 246 kernels + 80 fat binaries，libgeneric 316 + 59，均 gfx1100；轨迹中两者的 kernel 都在跑。
5. **历史 17 个缺失算子？** 16 个已由上游实现并实际执行；`attn_prefix_self` 由补丁 0001 注册后执行 708 次/图；另外本轮新发现并修复 VAE 宽头 attention（`attn_dense` 768/1152）的注册缺口。未在图中出现的算子（如 `scatter_add_rows`）标注“未执行”，未伪造证据。
6. **1024²、20 步首张图多少秒？** **18.07 s**（COND 0.047 / DENOISE 17.725 / DECODE 0.294）。
7. **1024² 热运行多少秒？** **18.46 s**（n=10 的 P50；P95 18.64 s；极差 18.43–18.64 s）。冷运行 P50 18.43 s（n=3，含 7.9–9.1 s 模型加载）。
8. **2048² 首张/热运行多少秒？** 首张 **102.59 s**；热运行 **105.48 s**（n=2 的 P50，denoise 103.9 s）。40 步：**209.06 s**（n=2）。
9. **最大显存与 Host RAM？** 24,536 MiB 卡上常驻 22.25–22.32 GiB；四格矩阵实测峰值 **24.05–24.14 GiB**（分辨率/步数不改变峰值）。Host RSS 峰值 1.79–2.03 GiB，swap 0。
10. **比标准 ComfyUI 快多少？** **没有数据**（G09 NOT_RUN，本机无 ComfyUI）。Radiance 侧四格矩阵：1024²/20 = 18.46 s（热），1024²/40 = 36.68 s，2048²/20 = 105.48 s，2048²/40 = 209.06 s。
11. **比优化 ComfyUI 快多少？** **没有数据**。
12. **HSA 与 HIP Backend 的性能差异？** 只有一个后端在跑，**无法比较**；HIP 仅承担设备/内存/属性。
13. **IQ8R 使用哪种 RDNA3 指令？** 原生 INT8 WMMA：`v_wmma_i32_16x16x16_iu8`（ISA 中 1,200 条），int32 累加 + 每组 f32 scale，输出 bf16。
14. **是否存在隐式 CPU Fallback？** 本次计算图中没有。轨迹里 42 种 kernel 全部在 GPU；未启用 reference-kernel 兜底。CPU 只做 tokenization/调度/编码。
15. **Runtime 移植是否改变计算结果？** 未改变：固定种子、三次独立进程、PNG SHA256 完全相同；与原生 Linux 的逐位对照无法做（无原生机），标注为 NUMERICALLY_EQUIVALENT（自洽 + 确定性），不是 BITWISE vs Linux。
16. **图像品质评测是否通过？** 缩减集目视与结构检查通过；全量 144 例与 PSNR/SSIM/LPIPS/CLIP/OCR 未完成 → **QUALITY_NOT_ESTABLISHED（相对 ComfyUI）**，但“生成可用”有图像为证。
17. **哪些优化有独立可重复收益？** 本轮**没有**实施优化，因此没有可宣称的收益；W07 给出候选与优先级。
18. **哪些技术可交付孟总？** ① WSL2 无 KFD 的 Radiance 运行方案（3 个补丁）；② 1024²/2048² 实测性能与显存账本；③ 42 种 kernel 的 dispatch 证据与 IQ8R ISA 证据；④ 一键复现脚本与探针套件。

---

## 1. 背景与目标

Radiance 2.9.0 是自研 AQL 推理引擎，原生 Linux 上直接使用 KFD。WSL2 只提供 `/dev/dxg`，因此上一阶段（QIR-RADIANCE-1.0）停在 `open("/dev/kfd")` 失败。本轮目标：不换原生 Linux、不伪造设备，完成真实 GPU 生成、性能与品质评测。

## 2. 根因分析

### 2.1 阻塞 A：AQL 后端把 KFD 当必需

`core/device/aql.cpp` 的 `init_devices()` 打开 `/dev/kfd` 失败即 `abort`。但队列（`hsa_queue_create`）、doorbell（`hsa_signal_store`）、完成信号、代码对象加载本来就是 HSA 公共 API。KFD 只用于：
- 主机等待的事件唤醒（`AMDKFD_IOC_WAIT_EVENTS`）；
- 用户态 SDMA 队列（copy list）；
- 可用显存查询、DRM 版本、topology sysfs。

### 2.2 阻塞 B：插件准入读 KFD sysfs

`libr3d/r3d_rows.cpp` 的 `rad_plugin_open()` 用 `/sys/class/kfd/kfd/topology/nodes` 判断是否有 gfx11 卡；WSL2 无此路径 → 返回 UNSUPPORTED → 整机不可用。

### 2.3 新发现：三项 WSL 语义差异 + 一项模型缺口

- **信号没有 event**（`amd_signal_t.event_mailbox_ptr == 0`）：原代码要求 fault 信号必须可阻塞等待。
- **VRAM 不能被 CPU 写**（`/proc/self/maps` 为 `---p`）：原代码在 topology 不可读时默认“可写”，参数环会写进不可写页。
- **无 SDMA 队列**：copy list 必须回退 copy kernel。
- **VAE 单头 attention 768/1152 缺 row**：kernel 早已编译，注册表只有 384。

## 3. 实现

三个最小补丁（`patches/`）：

| 补丁 | 内容 |
|---|---|
| 0001 | `attn_prefix_self` 注册（承自 1.0） |
| 0002 | `aql.cpp`：DXG 自举、kfd 可选、fault 信号无 event 可接受、VRAM 可写性实测、host_wait 轮询、dispatch 轨迹 |
| 0003 | `libr3d`：跨平台设备发现 + `attn_dense` 768/1152 行 |

**没有改动**任何 kernel 数学、AQL 提交语义、调度策略。

## 4. 验证

### 4.1 物理能力（W01）

HSA queue/signal/pool/code object/dispatch 全 PASS；三项差异量化（无 event、VRAM `---p`、无 SDMA）。探针还定位了两个 AQL 包陷阱（16 位 header、setup 只装维数、隐式 kernarg 必须填），证明引擎原本的填充是对的。

### 4.2 端到端（W05）

| 分辨率/步数 | 墙钟 | 文件 |
|---|---:|---|
| 512²/4 | 0.91 s | evidence/W05/first_image_512.png |
| 1024²/20 | 18.07 s | evidence/W05/first_image_1024.png |
| 2048²/20 | 102.59 s | evidence/W05/first_image_2048.png |

8,668 次 dispatch（请求内；整会话 10,032） / 42 种 kernel；固定种子三次独立进程 PNG 逐字节一致。

### 4.3 IQ8R 计算路径（W06）

ISA 证据：`v_wmma_i32_16x16x16_iu8` 1,200 条；kernel `r3dh_gemm_i8a8_tiled_kernel<4,2,false,256>` 2,560 次/图。**原生 INT8 W8A8**。

## 5. 性能

见 `PERFORMANCE_REPORT.md`（W08）：四格矩阵的冷/暖/热账本、P50/P95、显存与 RSS。

| cell | 分辨率 | 步数 | 冷 P50 (n) | 热 P50 (n) | ms/step | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|
| B01 | 1024² | 20 | 18.43 s (3) | 18.46 s (10) | 898–903 | 24.13 GiB |
| B02 | 1024² | 40 | 36.53 s (3) | 36.68 s (8) | 902–907 | 24.12 GiB |
| B03 | 2048² | 20 | 105.26 s (1) | 105.48 s (2) | 5185–5198 | 24.07 GiB |
| B04 | 2048² | 40 | — | 209.06 s (2) | 5191 | 24.09 GiB |

（2048² 的样本量小，P95 不具备统计意义，已在 W08 注明。）

## 6. 品质

见 `QUALITY_REPORT.md`（W10）：缩减集、确定性、目视结论；客观指标与全量集标注未完成。

## 7. 结论与建议

- WSL2 可作为 Radiance 的**研究/演示**平台；产品准入需补 ComfyUI A/B、全量品质、长稳。
- 上游建议拆 PR-A（设备发现）、PR-B（attention 注册）、PR-C/D（WSL2 运行时）分别评审。
- 本轮 Draft PR：**#24** https://github.com/AIwork4me/qwen-image-rocm/pull/24（base main，head mission/qir-radiance-1.1-wsl2-runtime）。
- 后续优化优先级：事件等待替代轮询 → 参数环预取 → copy 与 GEMM 重叠。