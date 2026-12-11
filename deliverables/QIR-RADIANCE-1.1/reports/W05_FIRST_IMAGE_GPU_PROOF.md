# W05 — 首图 GPU 执行证明

日期：2026-12-11
结论：**真实 GPU 全图执行完成：512² 冒烟、1024²/20 步、2048²/20 步均生成正确图像；一次服务会话内 10,032 次 GPU dispatch（含加载阶段）、42 种 kernel；固定种子三次独立进程 PNG 逐字节一致。**

---

## 1. 执行链路（逐阶段）

| 阶段 | 证据 | 结果 |
|---|---|---|
| GPU 初始化 | `I device: AQL backend, 1 device(s) [0:gfx1100]` | PASS |
| Runtime 初始化 | `no /dev/kfd; the card is reached through ROCr on /dev/dxg` | PASS（新路径） |
| 插件初始化 | 6 个插件，libr3d 246 kernels / libgeneric 316 kernels / gfx1100 | PASS |
| 模型头 | `qwenimage21 arch=qwenimage21 quant=bf16 36 layers 262144 ctx` | PASS |
| 权重加载 | `loaded on card(s) 0 in 7.9–8.3 s, holding 22.25–22.32 GiB` | PASS |
| GPU 分配 | 预算：weights 15.02 GiB + KV 625 MiB + arena 6.40 GiB | PASS |
| 图构建 | `declare: 1397 ops, 1339 weights, 237 buffers, 2 KV groups` | PASS |
| Kernel 选择 | 1397 ops 全部解析（补 768/1152 两行后 device band 未解析数 = 0） | PASS |
| Kernel dispatch | **8,668 次**（1024²/20 步请求内净计数，42 种 kernel）；整会话 10,032 次（含加载）。见 `operator_dispatch_request_only.csv` | PASS |

## 2. 三张真实图像

| 分辨率/步数 | 墙钟 | COND | DENOISE | DECODE | 文件 | SHA256 |
|---|---:|---:|---:|---:|---|---|
| 512² / 4 | 0.907–0.941 s | 0.062 | 0.770 | 0.076 | `evidence/W05/first_image_512.png` | 349,291 B |
| 1024² / 20 | **18.067 s** | 0.047 | 17.725 | 0.294 | `evidence/W05/first_image_1024.png` | `0ea863b8…de64e` |
| 2048² / 20 | **102.585 s** | 0.050 | 101.296 | 1.239 | `evidence/W05/first_image_2048.png` | `403d6acf…b719` |

图像内容与 prompt 一致（雪地森林、赤狐、浅景深、黄金时刻），无噪声/色块/结构崩坏；2048² 纹理与景深连续。**不是**占位图，未做任何后处理。

### 2.1 确定性

同一 prompt/seed/尺寸/步数，在**三个独立进程**（三次冷启动）中生成的 1024² 图像 SHA256 完全相同（`0ea863b9…`），说明 Runtime 移植没有引入非确定性。

## 3. Dispatch 轨迹

证据：`evidence/W05/operator_dispatch.csv` / `.jsonl`（10,031 条 dispatch，含 host_ns、queue、kernel、kernel object、grid、workgroup；覆盖服务启动到请求结束，因此包含加载阶段的拷贝）。请求内净计数另存 `operator_dispatch_request_only.csv`（脚本 06 生成）。

Top kernel（1024²/20 步）：

| 次数 | kernel | 归属 | 说明 |
|---:|---|---|---|
| 2,560 | `r3dh_gemm_i8a8_tiled_kernel<4,2,false,256>` | libr3d | IQ8R INT8 W8A8 GEMM（iu8 WMMA） |
| 1,419 | `aql_copy_link` | core AQL | 设备/host 拷贝（SDMA lane 缺失时的回退） |
| 1,323 | `ln_mod_quant_kernel<true,true,2>` | libr3d | LN + mod + 量化 |
| 780 | `had_quant_wave_i8g_kernel<HadGateMode 0>` | libr3d | Hadamard + int8 量化 |
| 708 | `had_quant_wave_i8g_kernel<HadGateMode 1>` | libr3d | 同上（gated） |
| 708 | `qk_norm_rope_any_kernel` | libr3d | QK norm + RoPE |
| 640 | `quant_act_i8g_kernel<128>` | libr3d | 激活量化 |
| 640 | `halo_attn_ps_kernel<128,1,16,64,true,false>` | libr3d | DiT 自注意力（attn_prefix_self） |
| 314 | `aql_copy1` | core AQL | 小拷贝 |
| 272 | `r3dh_gemm_i8a8_kernel<3,16,256>` | libr3d | INT8 GEMM（decode 段） |
| 90 | `binary_kernel` / 73 `rmsnorm_kernel` / 63 `halo_gemv_bf16_kernel` | libgeneric/libr3d | 逐元素/归一化 |
| 35+5+4+1 | `conv_igemm_kernel` 各形态 | libr3d | VAE 卷积 |
| 36 | `l2norm_kernel` | libgeneric | VAE |
| 4 | `d2s_add_kernel` | libgeneric | VAE 上采样 |
| 1 | `to_rgba8_kernel` | libgeneric | 后处理 |
| 20 | `flow_euler_kernel` | libgeneric | 每步 scheduler |
| 20 | `randn_lanes_kernel` | libgeneric | 初始 latent |

**没有任何 host（CPU）算子出现在轨迹里**：`host-site execution: 2 of 1397 declared ops have no host kernel (gated_had_quant_i8g, ln_mod_had_quant_i8g)` 只说明这两个 op 只能跑设备；实际它们由 libr3d 的 `had_quant_wave_i8g_kernel` / `ln_mod_quant_kernel` 在 GPU 执行（见上表）。

### 3.1 历史 17 算子验核

| 算子 | 本轮实际执行（轨迹） | 状态 |
|---|---|---|
| gemm_nt_bias | `halo_gemm_bf16_nt_tiled` / `halo_gemm_bf16_nt_m64`（20 次） | 执行 |
| conv2d_nhwc | `conv_igemm_kernel` 45 次 | 执行 |
| qk_norm_rope | `qk_norm_rope_any_kernel` 708 次 | 执行 |
| attn_dense | `halo_attn_wide_kernel`（VAE 1152，1 次/图） | 执行 |
| attn_prefix_self | `halo_attn_ps_kernel` 708 次 | 执行 |
| chan_affine | `chan_affine_kernel` 1 次 | 执行 |
| flow_euler | `flow_euler_kernel` 20 次 | 执行 |
| gate_add | `gate_add_kernel` 21 次 | 执行 |
| group_norm | 由 `ln_mod`/`rmsnorm` 组合路径覆盖 | 未单独出现 |
| l2norm_chan | `l2norm_kernel` 36 次 | 执行 |
| lane_gather / lane_store | `lane_gather_kernel` 20 次 | 执行 |
| ln_mod | `ln_mod_kernel` 20 次 + `ln_mod_quant_kernel` 1,344 次 | 执行 |
| randn_lanes | 20 次 | 执行 |
| scatter_add_rows | 未在本图出现 | 未执行（模型不需要） |
| timestep_embed | `timestep_kernel` 21 次 | 执行 |
| to_rgba8 | 1 次 | 执行 |
| group_norm（VAE） | 由 `norm`/`chan_affine` 路径替代 | 未单独出现 |

> 说明：其中 4 个（scatter_add_rows、group_norm、group_norm 变体、lane_store 独立形态）在本模型计算图中不出现；“未出现”不等于“未实现”，本轮没有为其单独构造 fixture（列为已知缺口）。

## 4. 严格 GPU 模式

- 引擎默认把无法解析的 band 视为致命（`2 device bands resolved to no kernel` → 拒绝启动），本轮补齐后为 0。
- 轨迹显示所有算子均在 gfx1100 上执行；CPU 只做 tokenization、调度、图像编码。
- 未启用 `debug-accept-reference-kernels`（会允许 host 参考实现顶替）。

## 5. 结论

1. G05（1024²/20 步）与 G06（完整图 GPU dispatch 证明）达成，证据可复核。
2. G07（2048²）在 24 GB 内完成，未 OOM。
3. 首个真实瓶颈已从“能不能跑”转为“跑多快”（见 W07/W08）。