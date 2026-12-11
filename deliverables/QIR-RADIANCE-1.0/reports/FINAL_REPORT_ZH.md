# QIR-RADIANCE-1.0 最终技术报告

日期：2026-12-11（Asia/Shanghai）
平台：Windows 11 10.0.26300.10248 + WSL 3.0.5.0 + Ubuntu 24.04.3 LTS + AMD Radeon RX 7900 XTX（gfx1100）
结论：**GPU 准入 PASS；Radiance 构建 PASS；引擎级 GPU 执行 BLOCKED（WSL2 无 /dev/kfd）；性能/品质 NOT_RUN；Decision C。**

---

## 第一部分：面向孟总的一页摘要

### 直接回答

1. **7900 XTX 是否真正运行 Radiance GPU 推理？**
   - **没有达到引擎级。** GPU 真实可用（R00 全 PASS）；libr3d 的 `gemm_nt_bias` kernel 也在 gfx1100 上通过 HIP 执行；但 Radiance 引擎在 WSL2 启动时 `open("/dev/kfd")` 失败并 abort，没有完成一次 Qwen-Image 生成。

2. **原先 17 个缺失算子解决了多少？**
   - 上游 2.9.0 已解决 **16/17**：4 个在 libr3d（`attn_dense`、`conv2d_nhwc`、`gemm_nt_bias`、`qk_norm_rope`），12 个在 libgeneric（`chan_affine`、`flow_euler`、`gate_add`、`group_norm`、`l2norm_chan`、`lane_gather`、`lane_store`、`ln_mod`、`randn_lanes`、`scatter_add_rows`、`timestep_embed`、`to_rgba8`）。
   - 最后 1 个 `attn_prefix_self`：内核 `halo_rad_attn_prefix_self` 已编入 libr3d.so，只缺 row；本包补上，行表 **245→246**。
   - 源码级已知缺口 **0**；但“已注册”不等于“已执行”，引擎级验证仍为 BLOCKED。

3. **1024² 首张图多少秒？** **NOT_RUN**（无引擎级生成；不引用 R9700 的 10.5 s，不理论推算）。
4. **2048² 首张图多少秒？** **NOT_RUN**（24 GB 是否容纳也未验证）。
5. **热运行 1024²/2048² 多少秒？** **NOT_RUN**。
6. **比标准 ComfyUI 快多少？** **没有数据**；ComfyUI 未在同环境冻结，Radiance 也未跑通。
7. **比优化 ComfyUI 快多少？** **没有数据**。
8. **是否存在图像品质退化？** **NOT_ESTABLISHED**；没有图，不能宣称无退化/退化。
9. **显存峰值？** 引擎级 **NOT_RUN**；容器 16.13 GiB，GPU 24536 MiB，测试前空闲 23354 MiB。
10. **哪些技术可马上迁移？** **没有 T1**；候选 VAE NHWC `conv2d`/`gemm_nt_bias`（T2）、conditioning K/V 缓存（T3），均未独立 A/B。
11. **推荐完整引擎替换还是局部迁移？** **局部技术迁移 + 原生 Linux 验证（Decision C）**。

### 状态总表

| Gate | 状态 | 说明 |
|---|---|---|
| G0 WSL GPU Qualification | **PASS** | gfx1100 真实识别、HIP/GEMM/事件/数值 |
| G1 Radiance Build | **PASS** | 2.9.0 gfx1100，libr3d 80 + libgeneric 59 个 gfx1100 bundle |
| G2 Full GPU Compute | **BLOCKED** | AQL 依赖 KFD；libr3d open 也依赖 KFD sysfs |
| G3 Numerical | **PARTIAL** | R00 GEMM/rocBLAS PASS；R04 row 数值 NOT_RUN |
| G4 Performance | **NOT_RUN** | B01–B08 未执行 |
| G5 Quality | **NOT_RUN** | 无图、无配对比较 |
| G6 Tech Transfer | **PARTIAL** | 补丁/文档/脚本；无独立 A/B |
| G7 Native Linux | **NOT_RUN** | 只有 WSL2 |

---

## 第二部分：完整科研报告

### 1. 方法与环境

- WSL GPU 路径判定为 **B. ROCDXG/librocdxg**：`/dev/dxg` 存在、`/dev/kfd` 不存在；`rocminfo` 打印 “WSL environment detected” 并枚举 gfx1100。
- ROCm 7.2.4（repo.radeon.com），HIP 7.2.53211，clang 22，librocdxg 1.2.2；`HSA_ENABLE_DXG_DETECTION=1`。
- 未安装 amdgpu DKMS；未使用 `HSA_OVERRIDE_GFX_VERSION`。
- 为避免全量 `rocm` 元包的 1.6 GB hipblaslt 单连接限速，采用最小 HIP 工具链 + aria2 多连接补包；这是安装策略，不影响运行时验证。

### 2. R00 — GPU 物理准入（PASS）

| 测试 | 结果 |
|---|---|
| 设备枚举 | RX 7900 XTX / gfx1100 / 24536 MiB / 48 HIP MP / warp 32 |
| gfx1100 dispatch | 设备端 marker 回读一致 |
| vector add 1M | max_abs = **0**；kernel 0.019671 ms；639.7 GB/s |
| H2D/D2H 256 MiB | 10.92 / 13.69 GB/s |
| pinned host alloc | PASS |
| 自写 BF16/FP16 GEMM 128³ | max_abs = 0；512³ 1.198/1.175 TFLOPS（朴素实现） |
| rocBLAS BF16 4096³ | **94.386 TFLOPS**；rel_l2 1.667e-3（256³ 校验） |
| rocBLAS FP16 4096³ | **92.242 TFLOPS**；rel_l2 2.069e-4 |
| hipBLASLt | 版本 100202（1.2.2），可用 |
| GPU event timing | PASS |

限制：`rocm-smi` 报 “amdgpu not found in modules”，WSL 预期；不伪造时钟/温度/功耗。

### 3. R01 — 上游与算子复审

- 上游 2.9.0 `acd90986`（2026-12-10）新增 `libgeneric`、`kernelcommon`、`libr2d`、`libcdna`、`libv20`。
- elestril 2.2.0、rkcth 2.4.1、bundabrg 1.8.1 都早于 `libgeneric`；17 个图像算子在它们的 libr3d 中仍是 0/17。
- 因此选 2.9.0 作为主验证对象，而不是 RDNA3 社区分支。
- 2.9.0 的 17 个算子覆盖：16 个 device row + 1 个注册缺口（`attn_prefix_self`）。
- 单卡不声明 `all_reduce`/`all_gather`（插件 `world<=1` 直接返回 0 / 不创建），所以单卡验证不涉及集合通信。

### 4. R02 — 构建与模型

- 源码 tar SHA256 `9eb98e4f…`；构建 608 步；`libr3d.so` 46,753,864 B；`libgeneric.so` 14,850,016 B。
- 代码对象：libr3d **80** 个 gfx1100 bundle，libgeneric **59** 个，qwenimage21 0（host 插件）。
- IQ8R：revision `6f3ec954`，17,324,531,712 B，SHA256 `99656ced…`，与 HF LFS OID 逐位一致。
- FP8：revision `b9465e10`，17,266,532,352 B；2.9.0 明确拒绝 legacy block-FP8。用 HTTP Range 取前 4 MiB + 稀疏扩展，`rad-info` header-only 复核 PASS（RAD2 / 16.08 GiB / qwenimage21 / block E4M3 128×128）；正文为 0，未推理；引擎加载拒绝未执行 → **UNSUPPORTED**。

### 5. R03 — 引擎执行与根因（BLOCKED）

原始日志：
```
E device: the AQL backend cannot start: /dev/kfd could not be opened: No such file or directory
Aborted (core dumped)
```

源码：
- `core/device/aql.cpp:386` `open("/dev/kfd")`；
- 失败后 `std::abort()`，无 host fallback；
- KFD 用于 WAIT_EVENTS、ALLOC/MAP/UNMAP/FREE MEMORY、CREATE/DESTROY QUEUE、doorbell mmap、AVAILABLE_MEMORY、drm_version；
- `libr3d/r3d_rows.cpp:3283-3310` 的 `rad_plugin_open` 还依赖 `/sys/class/kfd/kfd/topology/nodes`，WSL 无此 sysfs，返回 **-18 DECLINED**。

因此有两个独立 WSL 阻塞：AQL 后端 + libr3d 能力探测。

HIP 层反证：
- `r3d_selftest libr3d.so --case gemm_bf16_nt_bias_tiled` → “ran, 3 output planes read back finite”；
- `HIP_VISIBLE_DEVICES=-1` → “skip no device visible”。
- 说明 kernel 本身能在 gfx1100 上跑，失败点是 Radiance 的运行时。

阶段状态：Model Loading（引擎）/Tokenization/TE/DiT/VAE/后处理/序列化 = **NOT_RUN**；无 selection table；无 CPU fallback 计数；无 strict 模式验证。

### 6. R04 — 最小修复

- 根因：注册缺口，不是内核缺失。
- 补丁：`libr3d/r3d_plugin.h` 声明 + `cAttnPrefixSelf` 约束 + 一行 `ROW_DEV_NOTUNE`。
- 构建后：`rows: 245 → 246`，`schemas: 69 → 70`；`nm -D` 显示 `halo_rad_attn_prefix_self` 导出。
- 数值：**NOT_RUN**；libr3d selftest 没有该 row 的 case builder，引擎也不能 dispatch。
- 补丁：`patches/0001-libr3d-register-attn-prefix-self.patch`。

### 7. R05/R06/R07 — 性能、A/B、品质

- B01–B04 FP8：**UNSUPPORTED**（2.9.0 拒绝 legacy block-FP8）。
- B05–B08 IQ8R：**NOT_RUN**（引擎 KFD 阻塞）。
- ComfyUI Baseline A/B：**NOT_RUN**；没有同环境 ComfyUI，也没有同初始 latent。
- 品质：**NOT_RUN**；24 prompts × 3 seeds × 2 分辨率未执行；PSNR/SSIM/LPIPS/CLIP/OCR 均无数据。
- 禁止用 R9700 或历史 Windows 数据推算；本报告没有这样做。

### 8. R08 — 技术迁移

- 没有 T1；候选 T2：VAE NHWC `conv2d`、`gemm_nt_bias`；T3：`ln_mod+quant`、conditioning K/V 缓存、int8 Q.K attention。
- AQL 后端对 WSL 不适用（T4），对原生 Linux 有研究价值（T3）。
- 所有“实测收益”= NOT_RUN；不能把源码存在当作产品收益。

---

## 第三部分：代码交付

### 仓库与分支

- 仓库：`https://github.com/AIwork4me/qwen-image-rocm`
- 分支：`mission/qir-radiance-1.0-wsl2-gfx1100`
- 提交：`41f480d`（含 65b4a2f/b914c01/6016190/7b96dc9 的增量提交；113+ files）
- 交付目录：`deliverables/QIR-RADIANCE-1.0/`
- **Draft PR #23**：https://github.com/AIwork4me/qwen-image-rocm/pull/23
  - base: `main`；head: `mission/qir-radiance-1.0-wsl2-gfx1100`；状态 OPEN + Draft
  - 未合并 main，符合任务要求

### 交付内容

- R00–R08 报告 + 证据副本（64 个文件，SHA256 索引）；
- `patches/0001-libr3d-register-attn-prefix-self.patch`；
- 11 个脚本（00–10）+ 共享 `_common.sh`；
- manifests（source/model/build/environment）；
- tests（R00 源码 + R04 测试计划）；
- product_kernels / integration_patches（明确标注未实测）；
- 原生 Linux 验证指南、复现指南、许可审查、限制。

### 复现命令

```bash
cd deliverables/QIR-RADIANCE-1.0
QIR_WORK=/home/rocm/qir bash scripts/00_check_environment.sh
QIR_WORK=/home/rocm/qir bash scripts/01_validate_gpu.sh
QIR_WORK=/home/rocm/qir bash scripts/02_build_radiance.sh
QIR_WORK=/home/rocm/qir bash scripts/03_prepare_models.sh
QIR_WORK=/home/rocm/qir bash scripts/04_generate_first_image.sh   # WSL 预期 exit 20 BLOCKED
QIR_WORK=/home/rocm/qir bash scripts/05_verify_gpu_dispatch.sh    # WSL 预期 exit 20
```

### 测试结果

- 脚本语法：11/11 `bash -n` OK；
- GitHub：分支已推送，Draft PR #23 已创建；
- `00_check_environment.sh` 实际执行 PASS（WSL，rc=0）；
- R00 源码可编译并 PASS；
- R04 补丁可编译、row 可注册；
- 引擎级测试 BLOCKED（预期）。

---

## 第四部分：风险与未完成事项

### 风险

| 风险 | 级别 | 处置 |
|---|---|---|
| WSL 无 KFD，Radiance 不能启动 | P0 | 原生 Linux 验证；或实现 HSA 后端 |
| libr3d 依赖 KFD sysfs | P0 | 改能力探测为 HIP gcnArchName |
| 24 GB 可能不够 2048² | P1 | 实测；OOM 记录，不降参数 |
| FP8 容器被 2.9.0 拒绝 | P1 | 用 IQ8R；FP8 仅历史对照 |
| 无 ComfyUI 同环境基线 | P1 | 重新安装/冻结后再做 A/B |
| 无品质数据 | P1 | 24×3×2 评测集，先冻结阈值 |
| Qwen 非商用许可 | 高 | 商业授权或换模型 |
| 没有原生 Linux | P0 | G7 NOT_RUN；这是产品准入前置 |

### 未完成

- G2/G4/G5/G7；R04 数值；FP8 完整权重与引擎拒绝复核；ComfyUI A/B；品质评测；上游 PR 推送。
- 这些全部标记 NOT_RUN/BLOCKED，没有用理论或他卡数据填充。

### 建议

1. **P0**：找一台原生 Linux + RX 7900 XTX，按 `NATIVE_LINUX_VALIDATION_GUIDE.md` 跑 G7；这是唯一能判断 Radiance 是否可用的路径。
2. **P0**：应用 R04 补丁，用 `debug-graph` 验证 17/17 device dispatch。
3. **P1**：先跑 1024²/20 步，记录峰值 VRAM；再决定 2048²。
4. **P1**：同环境 ComfyUI Baseline A/B + 24×3×2 品质集。
5. **P2**：只做 VAE NHWC conv2d / gemm_nt_bias 的独立 A/B；没有数据不迁移。

---

## 附录：关键证据

| 主张 | 证据 |
|---|---|
| gfx1100 真实识别 | `evidence/R00/rocminfo.txt`、`r00_core.out` |
| rocBLAS 94.39/92.24 TFLOPS | `evidence/R00/r00_rocblas.out` |
| 2.9.0 构建 | `evidence/R02/build_manifest.txt`、`*_offloading.txt` |
| IQ8R 哈希 | `evidence/R02/model.sha256` |
| AQL/KFD 阻塞 | `evidence/R03/debug_graph_aql_failure.log` |
| libr3d open -18 | `evidence/R03/plugin_open_wsl.txt` |
| row 245→246 | `evidence/R04/row_registration_evidence.txt` |
| 未生成图/未 A/B/未品质 | `reports/R05`、`R06`、`R07` |

---

**最终声明**：本报告只报告真实执行的实验。未执行的测试全部标为 NOT_RUN/BLOCKED/UNSUPPORTED；没有把 CPU 结果标为 GPU，没有用他卡数据推算，没有把 WSL2 数据当作原生 Linux 产品性能。
