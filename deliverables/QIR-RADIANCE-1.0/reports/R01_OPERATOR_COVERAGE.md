# R01 — Qwen-Image 2.1 算子覆盖矩阵（RDNA3 / gfx1100，Radiance 2.9.0）

日期：2026-12-11
状态：**源码级覆盖审计完成，运行时验证未完成（R03）**。
数据源：Codeberg `StillDeadcode/radiance` @ `acd90986892f8c6da16342989a24fc4850191d2a`（2.9.0），以及本地 2.2.0 源码；
完整机读表见 `../evidence/R01/operator_coverage.csv`。

## 1. 状态定义

| 状态 | 含义 |
|---|---|
| `GPU_IMPLEMENTED` | 源码存在该算子的 device kernel，但未确认注册/调度 |
| `GPU_REGISTERED` | kernel library 的 `RadKernelInfo` 表中有该 op 的 device row，可被 selector 选中 |
| `GPU_DISPATCHED` | 运行时 selection table / dispatch 证明选中了 device row |
| `GPU_NUMERICALLY_VERIFIED` | 真机 GPU 输出与 CPU reference 在冻结阈值内一致 |
| `CPU_FALLBACK` | selector 最终落到 libavx/libref |
| `NOT_IMPLEMENTED` | 没有任何实现 |
| `IMPLEMENTED_NOT_REGISTERED` | kernel 已编译进设备库，但没有 row（本轮的 `attn_prefix_self`） |

## 2. 汇总

Qwen-Image 2.1 插件声明的 23 个核算子 + VAE 子图 6 个算子，共 29 个 op 名。去除重复后按设备覆盖统计：

| 分类 | 2.2.0（elestril 基线） | 2.9.0 上游 |
|---|---:|---:|
| 17 个历史缺失图像算子中，有 gfx11 device row | 0 | 16 |
| 17 个中，内核已编译但无 row | 0 | 1（`attn_prefix_self`） |
| 17 个中，完全无 gfx11 实现 | 17 | 0 |
| 其余 Qwen-Image 核心算子（GEMM/quant/norm/KV/attention 等） | 有 | 有 |

注意：`GPU_REGISTERED` 只说明“可以被选中”，不等于“已执行”。真正的 `GPU_DISPATCHED` 必须在 R03 用 `debug-graph` 的 selection table 和 dispatch 记录证明。

## 3. 17 个历史缺失算子逐项表

| # | 算子 | 模型阶段 | 2.9.0 gfx11 状态 | 注册位置（行） | 内核实现 | 数据类型 | 形状约束（摘要） |
|---:|---|---|---|---|---|---|---|
| 1 | `attn_prefix_self` | DiT 去噪注意力 | **IMPLEMENTED_NOT_REGISTERED** | libr3d 无；libgeneric 无 | `libhalo/halo_attn_gen.hip`（编入 libr3d） | bf16；可选 i8 Q.K / E4M3 P.V | head_dim 128；gqa ≤ 8；block 16；bf16 cache |
| 2 | `attn_dense` | 文本编码器 / VAE mid-block | GPU_REGISTERED | libr3d 1794/1800/1806/1812/1856 | `libhalo/halo_attn_dense_bf16.hip` | bf16；f32 累加 | head_dim 80/128/256/384；gqa 1/2/4/8 |
| 3 | `chan_affine` | VAE 输入/输出缩放 | GPU_REGISTERED（libgeneric） | libgeneric 1263/1268 | `libgeneric/gen_image.hip:1340` | bf16 或 f32 | n ≤ 64；任意 M；row pitch |
| 4 | `conv2d_nhwc` | VAE encoder/decoder | GPU_REGISTERED | libr3d 1818 | `libhalo/halo_conv2d_nhwc.hip` | bf16；f32 累加 | NHWC；k=1/3；stride 1/2；same/valid |
| 5 | `flow_euler` | flow-matching 采样 | GPU_REGISTERED（libgeneric） | libgeneric 1248 | `gen_image.hip:1242` | bf16；f32 算术 | 任意 M；guidance/preview/repaint |
| 6 | `gate_add` | DiT gated residual | GPU_REGISTERED（libgeneric） | libgeneric 1208 | `gen_image.hip:1030` | bf16 | 任意 M；row pitch |
| 7 | `gemm_nt_bias` | VAE 1×1 linear | GPU_REGISTERED | libr3d 2077 | `libhalo/halo_gemm_nt_bias.hip` | bf16；f32 累加 | M/N/K 按 band |
| 8 | `group_norm` | VAE GroupNorm | GPU_REGISTERED（libgeneric） | libgeneric 2056 | `gen_rad_group_norm`（3 launch） | bf16/f32；f32 统计 | n%8==0 ≤8192；groups ≤256 |
| 9 | `l2norm_chan` | VAE channel L2 norm | GPU_REGISTERED（libgeneric） | libgeneric 1273 | `gen_image.hip:1452` | bf16 | 任意 M；wave/pixel |
| 10 | `lane_gather` | latent lane gather | GPU_REGISTERED（libgeneric） | libgeneric 1228 | `gen_image.hip:1186` | bf16 | 任意 M；row pitch |
| 11 | `lane_store` | latent lane store | GPU_REGISTERED（libgeneric） | libgeneric 1233 | `gen_image.hip:1204` | bf16 | 任意 M；row pitch |
| 12 | `ln_mod` | DiT LayerNorm+modulation | GPU_REGISTERED（libgeneric） | libgeneric 1183 | `gen_image.hip:974` | bf16 | 任意 M；row pitch |
| 13 | `qk_norm_rope` | Qwen3-VL QK norm+RoPE | GPU_REGISTERED | libr3d 1921 | `libr3d/r3d_qk_norm_rope.hip` | bf16 | head_dim 32..1024；rotary_dim 64..head_dim；M≤64 走 chip，长前缀走 libgeneric |
| 14 | `randn_lanes` | latent Philox 噪声 | GPU_REGISTERED（libgeneric） | libgeneric 1238/1243 | `gen_image.hip:1221` | bf16/f32 | 任意 M；一个 seed 一条 lane |
| 15 | `scatter_add_rows` | vision deepstack scatter-add | GPU_REGISTERED（libgeneric） | libgeneric 1303 | `gen_image.hip:1541` | bf16 | 任意 M；row pitch |
| 16 | `timestep_embed` | timestep MLP | GPU_REGISTERED（libgeneric） | libgeneric 1213/1218 | `gen_image.hip:1120` | bf16/f32 | 任意 M；row pitch |
| 17 | `to_rgba8` | 像素序列化 | GPU_REGISTERED（libgeneric） | libgeneric 1288 | `gen_image.hip:1498` | bf16 → u8 RGBA | 任意 M；row pitch |

补充：`all_reduce` / `all_gather` 只在 `world > 1` 时由插件声明（`qwenimage21.cpp` 的 `all_reduce()` 在 `world<=1` 直接返回 0；`all_gather` 在 `world>1` 分支才创建）。单卡验证不涉及集合通信；双卡时才需要 libr3d 的 all-reduce/all-gather 行。

## 4. 其余核心算子（非 17 个历史清单）

| 算子 | 2.9.0 gfx11 状态 | 备注 |
|---|---|---|
| `gemm_nt`（bf16） | GPU_REGISTERED | libr3d m16/tiled + libgeneric |
| `gemm_nt_q`（i8a8 / i8a8h） | GPU_REGISTERED | libr3d `r3d_gemm_i8a8.hip` 等；IQ8R 主路径 |
| `quant_act_i8g` | GPU_REGISTERED | IQ8R 激活量化 |
| `gated_quant_fp8` | GPU_REGISTERED | 仅 bf16/fp8 容器路径 |
| `kv_store` | GPU_REGISTERED | bf16/f16/fp8 KV |
| `embed_lookup` / `gather_rows` / `scatter_rows` | GPU_REGISTERED | 文本/vision 行搬运 |
| `rmsnorm` / `add` / `silu` / `softmax` | GPU_REGISTERED | libr3d/libgeneric |
| `all_reduce` | GPU_REGISTERED（tp>1） | libr3d halo_ar_* |
| `all_gather` | 需 R03 确认（tp>1） | 单卡不声明 |

## 5. 与历史结论的差异

QIR-RADIANCE-0.1 在 2.2.0 上得到“17/17 无 gfx1100 原生 row”。本轮在 2.9.0 上得到：
- 16/17 已有 device row（4 个 libr3d + 12 个 libgeneric）；
- 1/17（`attn_prefix_self`）是注册缺口，内核已存在；
- 因此“Radiance 完全不能使用 GPU 生成 Qwen-Image”这一结论在当前上游上**不再自动成立**，必须由 R03/R04 的真机执行来判定。
- 同时，历史结论在其版本范围内没有错：2.2.0 确实 0/17；问题被上游的 libgeneric 重构解决了大部分。

## 6. 运行时验证计划（R03）

1. 用 2.9.0 构建 gfx1100，加载 IQ8R 容器；
2. 以 `debug-graph: true` 运行，抓取 selection table，逐 op 记录 plugin/domain/kernel；
3. 检查是否出现 `libavx`（host）行；
4. 在未打补丁前，预期 `attn_prefix_self` 落到 `libavx`；
5. 打 R04 的一行注册补丁后重跑，确认落到 `libr3d`；
6. 只有 selection table 显示 device、且 `profile-ops`/AQL stamp 有 kernel 时间，才把状态改为 `GPU_DISPATCHED`。

在完成上述步骤前，CSV 中所有 `Runtime Verified` 均为 `NOT_RUN`，不得对外宣称 GPU 路径已通过。
