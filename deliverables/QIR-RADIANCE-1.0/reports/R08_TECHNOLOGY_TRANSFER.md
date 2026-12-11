# R08 — Radiance 加速技术提取与产品迁移评估

日期：2026-12-11
状态：**源码级技术盘点完成；全部“实测收益”= NOT_RUN**
原因：R03 引擎无法在 WSL2 启动；没有端到端 profiling，也没有可对比的 ComfyUI 基线。因此本报告只做**技术识别、源码定位、可移植性判断**，不虚报收益。

---

## 1. 结论先行

1. Radiance 2.9.0 的真正技术价值不在“某个神奇 kernel”，而在四层：
   - **融合算子**（norm+quant、gate+residual、QK norm+RoPE、conv2d NHWC、prefix attention）；
   - **量化格式与 kernel 协同设计**（IQ8R：Hadamard 旋转 + 两级 scale + int8 W8A8）；
   - **图级缓存**（Qwen-Image conditioning K/V 在 t=0 计算一次，denoise 复用）；
   - **运行时工程**（AQL 自有队列、arena、pinned pool、selection table、per-op profiling）。
2. 对现有 Linux/ROCm 图像产品，**最值得先验证的不是整套引擎替换，而是 2–3 个可独立集成的 kernel/图级优化**：
   - 候选 A：DiT 的 `ln_mod + quant` 融合（若产品使用 FP8/IQ8R）；
   - 候选 B：Qwen-Image conditioning K/V 缓存 + prefix attention（图级，不依赖 RDNA4）；
   - 候选 C：VAE 的 NHWC `conv2d` 隐式 GEMM（gfx11 已有实现）。
3. 这三项都**尚未**在本任务中做独立 A/B，不能标 T1；只能标 T2/T3，并给出验证门槛。
4. AQL 后端是 Radiance 的核心性能资产，但它**依赖 `/dev/kfd`**，在 WSL2 不可用；对原生 Linux 产品有研究价值，对 WSL 产品不适用。
5. 所有代码为 Apache-2.0；Qwen-Image 权重/容器为 Qwen Research License（非商用），两者必须分开评估。

---

## 2. 技术转移矩阵

说明：
- “RDNA3 可用性”指源码/代码对象层面，不等于已实测；
- “实测收益”一栏全部为 **NOT_RUN**，因为本轮没有引擎级 benchmark；
- T1 立即产品化、T2 少量适配、T3 研究价值、T4 不适用。

| # | 技术 | 源码位置 | RDNA3 可用性 | 实测收益 | 品质风险 | 产品集成成本 | 建议 |
|---:|---|---|---|---|---|---|---|
| 1 | DiT `ln_mod`（LayerNorm + modulation） | `libgeneric/gen_image.hip:974`；`libgeneric/gen_rows.cpp:1183` | gfx1100 row 已注册 | NOT_RUN | 低（语义等价） | 中（需替换 ComfyUI 的 LayerNorm+modulation 链） | T3 |
| 2 | `ln_mod + quant` 融合 | `gen_image.hip:1022/1026`（fp8 / i8g） | gfx1100 row 已注册 | NOT_RUN | 中（量化语义） | 中 | T3 |
| 3 | `gate_add`（tanh gate residual） | `gen_image.hip:1030`；row 1208 | gfx1100 | NOT_RUN | 低 | 低-中 | T3 |
| 4 | `qk_norm_rope` 融合 | `libr3d/r3d_qk_norm_rope.hip`；row 1921 | gfx1100 | NOT_RUN | 低 | 中（需接 Qwen3-VL 布局） | T3 |
| 5 | `attn_prefix_self`（prefix KV + 自身行） | `libhalo/halo_attn_gen.hip`；R04 row | gfx1100（已注册，数值未验） | NOT_RUN | 中（paged/block 16 约束） | 高（需 KV cache 管理） | T3 |
| 6 | int8 Q.K 的 attention | `halo_attn_gen.hip` 的 `qk="i8"`；`libr3d/r3d_quant_fp8.hip` | gfx1100 代码路径存在 | NOT_RUN | 中-高（int8 分数） | 高 | T3 |
| 7 | Qwen-Image conditioning K/V 缓存 | `arch/qwenimage21/qwenimage21.cpp`（COND pass、KV group、`attn_prefix_self`） | 与架构无关；gfx11 需要 #5 | NOT_RUN | 低（t=0 条件精确缓存） | 高（改采样器/图） | T3 |
| 8 | IQ8R 量化格式 | `data/recipes`、`libquant/`、`libr3d/r3d_gemm_i8a8.hip` | gfx1100 | NOT_RUN | 中（厂商称 PSNR 32.6 dB，未独立验证） | 很高（转换+训练/校准） | T3 |
| 9 | 融合 dequant + GEMM（w4/w5/w8、fp8、mxfp4） | `libr3d/r3d_gemm_*.hip`；`r3d_gemm_iqr.hip` | gfx1100 | NOT_RUN | 中 | 高 | T3 |
| 10 | VAE `conv2d_nhwc` 隐式 GEMM | `libhalo/halo_conv2d_nhwc.hip`；row 1818 | gfx1100 | NOT_RUN | 低-中（NHWC 布局） | 中 | T2（值得先做 kernel 级 A/B） |
| 11 | `gemm_nt_bias`（1×1 VAE linear） | `libhalo/halo_gemm_nt_bias.hip`；row 2077 | gfx1100 | NOT_RUN | 低 | 低-中 | T2 |
| 12 | QKV / RoPE / KV store 融合 | `libr3d/r3d_model_bf16.hip`、`r3d_qkv_norm_rope.hip`（libgeneric） | gfx1100 | NOT_RUN | 低-中 | 中 | T3 |
| 13 | AQL 自有队列 / 低 launch 开销 | `core/device/aql.cpp` | **WSL 不可用**（需 /dev/kfd）；原生 Linux 可用 | NOT_RUN | 低（执行层） | 很高（替换运行时） | T4（WSL）/T3（Native Linux） |
| 14 | Arena / persistent buffers / 无 step-path malloc | `core/mem/`、`core/runtime/`、`core/build/rad_bufplan.cpp` | 设计可移植 | NOT_RUN | 低 | 高 | T3 |
| 15 | Pinned host pool | `core/device/hip.cpp`、`aql.cpp` | WSL pinned 可用（R00 PASS） | NOT_RUN | 低 | 中 | T3 |
| 16 | Kernel registry / selection table / constraints | `core/plugin/select.cpp`、`core/build/startup.cpp` | 与架构无关 | NOT_RUN（工程价值） | 低 | 中 | T3（设计借鉴） |
| 17 | Per-op profiling / AQL stamp / debug-graph | `RADIANCE_AQL_STAMP`、`profile-ops`、`debug-graph` | WSL 不可用（引擎不启动） | NOT_RUN | 无 | 低 | T3（工具借鉴） |
| 18 | 旧 block-FP8 容器路径 | 1.x 格式 | 2.9.0 拒绝 | UNSUPPORTED | 高（旧格式） | — | T4 |

---

## 3. 最高价值的三个候选与验证门槛

### 候选 A：VAE `conv2d_nhwc` + `gemm_nt_bias`（T2）

- 为什么：VAE decode 在 2048² 占比会上升；NHWC 隐式 GEMM 在 gfx11 已编译，且不依赖 AQL 之外的运行时。
- 需要做：把 kernel 从 libr3d/libhalo 抽成独立 .so 或集成到 ComfyUI 的自定义 op；用真实 VAE 张量做 CPU/GPU 对照；测 MIOpen vs 该 kernel 的延迟。
- 门槛：数值 max_abs/rel_l2 通过；在 1024²/2048² 上端到端有可重复收益；不改变图像。
- 现状：NOT_RUN。

### 候选 B：Conditioning K/V 缓存 + prefix attention（T3）

- 为什么：Qwen-Image 的文本/参考图条件在 t=0 固定，Radiance 把 K/V 缓存进 KV group，denoise 只算图像行；这是图级优化，不依赖 RDNA4。
- 需要做：在 ComfyUI/diffusers 侧实现“条件 K/V 只算一次 + 每步 prefix+own attention”；需要改采样循环与 attention 接口。
- 门槛：与基线同初始 latent 的中间张量/图像对照；显存增量可接受；端到端收益可测。
- 现状：NOT_RUN；R04 的 row 只是让 gfx11 有设备实现，不等于端到端可用。

### 候选 C：`ln_mod + quant` 融合（T3）

- 为什么：DiT 每层每步都要做 norm+modulation+量化，融合可减少 global memory 往返。
- 需要做：确认产品使用 FP8 还是 IQ8R；用对应 row；做算子级 microbenchmark 与整图 A/B。
- 门槛：数值语义一致；融合后不改变量化 scale；端到端收益 > 噪声。
- 现状：NOT_RUN。

---

## 4. 不建议迁移的部分

- **AQL 后端到 WSL**：需要重写 KFD ioctl 为 HSA，风险高、收益未证；WSL 不是产品平台。
- **整套 Radiance 引擎替换 ComfyUI**：没有端到端数据、没有品质数据、没有 Native Linux 验证；当前不具备决策依据。
- **旧 block-FP8 容器**：2.9.0 已拒绝，迁移没有未来。
- **IQ8R 量化格式直接替换产品权重**：需要重训/校准与品质验证，不能因为“都是 8-bit”就认为等价。

---

## 5. 许可

- Radiance 引擎：Apache-2.0，允许商业集成（需保留 NOTICE）。
- Qwen-Image 2.1 容器/权重：Qwen Research License，**非商用**；产品化必须替换为可商用模型或取得授权。
- 任何把 Radiance kernel 抽到产品的行为，都要单独做 license review（见 R09 `LICENSE_REVIEW.md`）。

---

## 6. 结论

- 技术盘点完成，但没有一项达到 T1；
- 最有希望的是 VAE NHWC conv2d / gemm_nt_bias（T2）与 conditioning KV cache（T3）；
- 所有“收益”必须等原生 Linux 引擎跑通后用真实 A/B 证明；
- 本轮不提供虚假的“已实测加速比”。
