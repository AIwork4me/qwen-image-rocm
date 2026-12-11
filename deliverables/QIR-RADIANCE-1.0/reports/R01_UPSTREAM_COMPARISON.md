# R01 — Radiance 上游版本比较与 RDNA3 算子覆盖复审

日期：2026-12-11（Asia/Shanghai）
状态：源码级审计完成；运行时验证待 R03。
审计对象：Radiance 上游 2.9.0（Codeberg, acd90986），并对照 2.2.0（本地源码 / elestril 分支基线）与三个社区分支。
本轮不沿用 QIR-RADIANCE-0.1 的结论，所有 17 个算子均在当前源码上重新检索。

## 1. 结论先行

1. **上游 2.9.0 与 2.2.0 相比发生了结构性变化**：新增 `libgeneric`（硬件无关的 GPU kernel library）、`kernelcommon`、`libr2d`、`libcdna`、`libv20`。Qwen-Image 2.1 的图像生成算子大部分被移入 `libgeneric/gen_image.hip`，不再只存在于 RDNA4 的 `libr4d`。
2. **历史“17 个算子全部缺失”的结论在 2.9.0 上不再成立**：
   - 4 个在 `libr3d` 有原生 device row：`attn_dense`、`conv2d_nhwc`、`gemm_nt_bias`、`qk_norm_rope`；
   - 12 个在 `libgeneric` 有 device row（gfx9/gfx11/gfx12 共用）：`chan_affine`、`flow_euler`、`gate_add`、`group_norm`、`l2norm_chan`、`lane_gather`、`lane_store`、`ln_mod`、`randn_lanes`、`scatter_add_rows`、`timestep_embed`、`to_rgba8`；
   - **1 个仍然没有 gfx11 row：`attn_prefix_self`**。它的 gfx11 内核 `halo_rad_attn_prefix_self` 已被 `libr3d/CMakeLists.txt` 从 `libhalo/halo_attn_gen.hip` 编译进 `libr3d.so`，但 `libr3d/r3d_rows.cpp` 没有对应的 `RadKernelInfo` 行。这是“已实现、已编译、未注册”的注册缺口，不是内核不可用。
3. **版本选择**：主验证对象应为上游 2.9.0（acd90986），不是 elestril 分支。elestril（2.2.0）和 rkcth（2.4.1）都早于 `libgeneric` 重构，17 个图像算子中只有少数在 `libr3d` 存在；选它们会把“上游已解决的 16 个算子”重新变成 CPU fallback。2.9.0 同时保留 `libr3d` 的 RDNA3 LLM 路径和 `libgeneric` 的跨架构图像路径，是当前唯一同时具备“图像算子覆盖 + RDNA3 支持”的上游版本。
4. 上述是**源码注册事实**，不是 GPU 执行证明。R03 必须用 `debug-graph`/selection table 和真实 dispatch 逐项确认；在 R03 之前，所有行在 CSV 中标记为 `NOT_RUN`。

## 2. 候选版本清单

| 仓库 | 分支/提交 | 提交日期 | 版本 | 与上游关系 | 与 RDNA3 有关的变更 | 图像算子状态 | 结论 |
|---|---|---|---|---|---|---|---|
| codeberg.org/StillDeadcode/radiance | main / `acd90986892f8c6da16342989a24fc4850191d2a` | 2026-12-10 | **2.9.0** | 原始上游 | — | 16/17 有 device row，1 个注册缺口 | **主验证对象** |
| github.com/elestril/radiance | main / `be9bcf820d64efac4bb60975dd13c68537d2da58` | 2026-11-25 | 2.2.0 | 上游 2.2.0 基线 | libr3d IQR expert rows、gfx1100 构建限制、selftest | 17/17 在 libr3d 无 row；无 libgeneric | 对照，不选 |
| github.com/rkcth/radiance | main / `a0958bd695a422f2a4f592b780b1bf9b144a1868` | 2026-12-04 | 2.4.1 | 上游 2.4.x 基线 | 文档/容器为主 | 无 libgeneric；17/17 无 gfx11 图像 row | 对照，不选 |
| github.com/bundabrg-hermes/radiance | main / `816e24bd46da0e7b6caafd5bdc3819a634c43750` | 2026-10-18 | 1.8.1 | 上游 1.8.1 | 无 libr3d 目录 | 完全不支持 RDNA3 | 不适用 |

说明：
- 四个仓库都以 Apache-2.0 发布引擎代码；Qwen-Image 2.1 权重与容器遵循 Qwen Research License（非商用），两者不能混为一谈。
- elestril/rkcth 的顶层目录列表中没有 `libgeneric`、`kernelcommon`、`libr2d`、`libcdna`、`libv20`，因此 2.9.0 的跨架构图像 kernel 不可能存在于这两个分支。
- bundabrg 1.8.1 没有 `libr3d` 目录，只有 libr4d，故 RDNA3 不适用。

## 3. 构建要求与运行环境

上游 2.9.0 README：
- Linux、git、CMake ≥ 3.21、Ninja、C++20；
- ROCm **10.1 或 7.2**，`hipcc` 在 PATH 或 `ROCM_PATH` 指定；
- ROCm 10.1 的 clang 有 VOPD pairing 非确定性，源码提供 `RAD_HIP_VOPD_REPEATABLE`；ROCm 7.2 不受影响；
- 设备 kernel 通过 `RAD_GPU_TARGETS` 选择；libr3d 接受 `^gfx11`，libgeneric 接受 `^gfx`；
- 无 GPU 时构建 host backend（libavx + libref），这是受支持的开发配置。

WSL2 特有风险：
- 不能安装原生 Linux amdgpu DKMS；必须走 Windows 驱动 + `/dev/dxg` + ROCDXG（librocdxg）；
- ROCm 7.2.x 属于 ROCDXG 兼容矩阵（librocdxg 1.2.0 / 7.2.x）；
- WSL 下 ROCm profiler / 硬件计数器支持有限，性能证据需以 HIP event、AQL stamp、selection table 和显存查询为主；
- 不得把 WSL2 数据当作原生 Linux 产品性能。

## 4. 为什么选 2.9.0

1. **覆盖率**：16/17 有 device row；2.2.0/2.4.1 为 0/17（libr3d），图像路径整体落 libavx。
2. **可维护性**：2.9.0 的 libgeneric 是上游正式结构，不是个人分支补丁；后续升级路径清晰。
3. **RDNA3 兼容性**：libr3d 仍在，libgeneric 明确支持 gfx11；libr3d 还直接编译了 libhalo 的 gfx11 wave32 attention/conv kernel。
4. **可修复性**：唯一缺口 `attn_prefix_self` 的 gfx11 内核已存在，只缺 row；最小补丁可以只有几行，不需要移植整个 RDNA4 kernel。
5. **模型支持**：2.9.0 支持 Qwen-Image 2.1 IQ8R/Turbo；FP8 旧容器（1.x block-FP8）在 2.9.0 被明确拒绝，见 R02。

## 5. 17 个算子的复审方法

历史列表来自 QIR-RADIANCE-0.1 的 `coverage_audit.json` / `RDNA3_KERNEL_COVERAGE.csv`（17 个 `missing_image_generation_ops`）。本轮：
1. 对 2.9.0 的 `libr3d/r3d_rows.cpp`、`libgeneric/gen_rows.cpp`、`libr4d/r4d_rows.cpp`、`libavx/avx_registry.cpp` 逐个检索 op schema 名（精确带引号匹配）；
2. 对 `libgeneric/gen_image.hip` 检索 `gen_rad_*` 入口；
3. 对 `libr3d/CMakeLists.txt` 确认 `libhalo/halo_attn_gen.hip` 等共享源码确实被编译；
4. 对 Qwen-Image 插件 `arch/qwenimage21/qwenimage21.cpp` 检索 `RAD_OP` 名称，建立插件算子集合；
5. 与 2.2.0 本地源码逐项对照，确认“历史 17 个”是被上游修复，而不是被改名规避。

结果见 `evidence/R01/operator_coverage.csv` 与 `R01_OPERATOR_COVERAGE.md`。

## 6. 关键源码位置

### 6.1 libr3d 已注册的 4 个

| 算子 | 行号（2.9.0 `libr3d/r3d_rows.cpp`） | 内核 |
|---|---|---|
| `attn_dense` | 1794, 1800, 1806, 1812（另有 1856） | `libhalo/halo_attn_dense_bf16.hip` |
| `conv2d_nhwc` | 1818 | `libhalo/halo_conv2d_nhwc.hip` |
| `qk_norm_rope` | 1921 | `libr3d/r3d_qk_norm_rope.hip` |
| `gemm_nt_bias` | 2077 | `libhalo/halo_gemm_nt_bias.hip` |

### 6.2 libgeneric 的 12 个

行号见 `libgeneric/gen_rows.cpp`：`ln_mod` 1183、`gate_add` 1208、`timestep_embed` 1213/1218、`lane_gather` 1228、`lane_store` 1233、`randn_lanes` 1238/1243、`flow_euler` 1248、`chan_affine` 1263/1268、`l2norm_chan` 1273、`to_rgba8` 1288、`scatter_add_rows` 1303、`group_norm` 2056。
内核入口在 `libgeneric/gen_image.hip`：`gen_rad_ln_mod` 974、`gen_rad_gate_add` 1030、`gen_rad_timestep_embed` 1120、`gen_rad_lane_gather` 1186、`gen_rad_lane_store` 1204、`gen_rad_randn_lanes` 1221、`gen_rad_flow_euler` 1242、`gen_rad_chan_affine` 1340、`gen_rad_l2norm_chan` 1452、`gen_rad_to_rgba8` 1498、`gen_rad_scatter_add_rows` 1541；`group_norm` 为 `gen_rad_group_norm`（libgeneric 内多 launch 实现）。

### 6.3 唯一缺口：`attn_prefix_self`

- `libhalo/halo_attn_gen.hip` 定义 `halo_rad_attn_prefix_self`；
- `libr3d/CMakeLists.txt` 第 190 行把该文件编入 `libr3d`；
- `libr3d/r3d_rows.cpp` 没有 `"attn_prefix_self"` 行（0 次匹配）；
- `libgeneric/gen_rows.cpp` 也没有该行；
- 结果：gfx1100 上唯一可用的实现是 `libavx/avx_gen_attn.cpp`（CPU），除非补一行注册。
- R04 的最小补丁方向：从 `libhalo/halo_rows.cpp` 复制 `cAttnPrefixSelf` 约束并添加一行 `ROW_DEV_NOTUNE("attn_prefix_self_h128_bf16", "attn_prefix_self", "attn", ..., halo_rad_attn_prefix_self)`。是否能在 gfx1100 上数值通过，必须由 R04 的真机测试决定，不能仅凭源码相似性断言。

## 7. 风险与未决项

- 源码注册 ≠ 运行时可调度。`rad_plugin_open` 会按 KFD topology 拒绝无 gfx11 卡的机器；WSL 无 `/dev/kfd`，这是 ROCDXG 路径需要重点验证的地方。
- libgeneric 行虽然声明 gfx9/gfx11/gfx12 通用，但仍需在 gfx1100 上实际编译、加载、执行。
- `attn_prefix_self` 的 gfx11 内核来自 libhalo（gfx1151）共享源码，gfx1100 上可能出现 wave/occupancy 或 LDS 差异；R04 必须做 CPU/GPU 数值对照。
- FP8 旧容器被 2.9.0 拒绝，使命中的 FP8 路径可能只能记为 UNSUPPORTED；IQ8R 是当前可服务路径。
