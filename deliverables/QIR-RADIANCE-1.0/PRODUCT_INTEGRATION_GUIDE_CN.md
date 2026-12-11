# 产品集成指南（现有 Linux 图像生成产品）

日期：2026-12-11
前提：**当前没有 T1（立即产品化）项**。以下均为 T2/T3 候选，必须先做独立 A/B 与品质验证。

---

## 1. 集成边界

### 不建议现在做
- 用 Radiance 整体替换 ComfyUI；
- 把 Radiance 的 AQL 后端搬到 WSL；
- 直接把 IQ8R 权重替换现有产品权重；
- 把 R9700 的公开数字当作 7900 XTX 的产品性能。

### 可以做（按优先级）
1. **VAE NHWC `conv2d` 隐式 GEMM**（T2）
2. **`gemm_nt_bias` 1×1 VAE linear**（T2）
3. **DiT `ln_mod + quant` 融合**（T3）
4. **Qwen-Image conditioning K/V 缓存 + prefix attention**（T3）

---

## 2. 候选 1：VAE `conv2d_nhwc`

### 源码
- Kernel：`libhalo/halo_conv2d_nhwc.hip`（由 libr3d 编译）
- Row：`libr3d/r3d_rows.cpp:1818`
- 约束：NHWC、k=1/3、stride=1/2、same/valid、可选 2× nearest upsample、bf16 in/weight/out、f32 accumulate。

### 集成方式
1. 从 libr3d 提取 kernel 与 launcher，保留 Apache-2.0 头；
2. 在现有产品中新增 HIP op：输入 NCHW → 转 NHWC（或让上游输出 NHWC）；
3. VAE 的 3×3/1×1 conv 替换为该 op；
4. 与 MIOpen 的 conv 做同张量对照。

### 验收
- max_abs / rel_l2 在 bf16 噪声量级；
- 1024²/2048² 的 VAE decode 延迟有可重复下降；
- 最终图像与基线在冻结阈值内；
- 不改变权重布局/量化。

### 现状
NOT_RUN；没有独立 benchmark。

---

## 3. 候选 2：`gemm_nt_bias`

### 源码
- Kernel：`libhalo/halo_gemm_nt_bias.hip`
- Row：`libr3d/r3d_rows.cpp:2077`
- 用途：VAE 的 1×1 linear + bias。

### 集成方式
- 把 1×1 conv 改写为 GEMM（M=HW, N=Cout, K=Cin）；
- 复用该 kernel 的 bias/activation 变体；
- 与现有 GEMM/1×1 conv 对照。

### 验收
- 同候选 1；
- 特别检查 N/K 非对齐与 M 很小（VAE 高分辨率）时的性能。

---

## 4. 候选 3：`ln_mod + quant` 融合

### 源码
- `libgeneric/gen_image.hip:1022/1026`
- rows：`libgeneric/gen_rows.cpp`

### 前提
- 产品必须已经使用 FP8 或 IQ8R 的量化 DiT；否则融合没有意义。
- 需要与量化 scale 的语义完全一致（不能“近似”）。

### 集成方式
- 在 DiT block 的 LayerNorm+modulation 后直接输出量化张量；
- 替换现有 norm + quant 两段；
- 用同一输入对照 norm 输出与量化 code/scale。

### 风险
- 量化 round/scale 语义不一致会导致整图漂移；
- 必须做逐元素与整图两级验证。

---

## 5. 候选 4：conditioning K/V 缓存（T3）

### 源码
- `arch/qwenimage21/qwenimage21.cpp`：COND pass、KV group、`attn_prefix_self`
- `libhalo/halo_attn_gen.hip`：prefix attention

### 思路
- Qwen-Image 的文本/参考图条件在 t=0 固定；
- 第一次 pass 计算并缓存 K/V；
- 每个 denoise step 只计算图像行，attention 读 prefix cache + 自身行。

### 集成难点
- 需要改采样循环与 attention 接口；
- 需要 KV cache 生命周期/显存管理；
- 需要与 ComfyUI 的 conditioning 机制对齐；
- 没有 Radiance 引擎时，必须自己实现等价逻辑。

### 收益预期
- 省掉每步对条件行的 K/V 投影与 attention；
- 条件行占比越大收益越大（长 prompt/参考图）；
- 但 1024² 下条件行远少于图像行，收益可能有限，必须实测。

---

## 6. 集成顺序建议

1. 先在原生 Linux 上跑通 Radiance 引擎（G7），拿到真实 op timing；
2. 选 VAE conv2d 做第一个独立 kernel A/B（低风险、边界清晰）；
3. 若产品使用 IQ8R，再做 ln_mod+quant；
4. conditioning KV cache 最后做（改图，风险最高）；
5. 每一步都要有：CPU/GPU 数值、整图对照、性能、回滚。

---

## 7. 不允许的集成方式

- 不保留 NOTICE；
- 把 Qwen 非商用权重打进商业产品；
- 用 CPU fallback 冒充 GPU；
- 用降低步数/分辨率/CFG 换“加速”；
- 没有 A/B 就宣称收益。
