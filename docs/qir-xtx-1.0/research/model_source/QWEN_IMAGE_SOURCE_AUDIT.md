# Qwen-Image 2.1 + ComfyUI 源码审计（MISSION QIR-XTX-1.0）

> 只读源码审计。未运行任何 GPU 代码，未修改源码树；权重仅读取 safetensors 头部（前 8 字节 little-endian u64 = header 长度，随后为 JSON header），**未将任何完整张量载入内存**。

## 0. 审计对象

| 项 | 值 |
|---|---|
| 仓库根 | `C:\Users\Rocm\Desktop\image` |
| ComfyUI 路径 | `phase2-comfyui\ComfyUI` |
| git commit | `b5a432157de6b8884f81104cd02926adf4d597e4`（`git rev-parse HEAD` 实测一致） |
| DiT 权重 | `weights\comfyui-split\diffusion_models\qwen_image_2.1_bf16.safetensors` |
| VAE 权重 | `weights\comfyui-split\vae\qwen_image_2.1_vae_bf16.safetensors` |
| 文本编码器 | `weights\comfyui-split\text_encoders\qwen3vl_8b_bf16.safetensors`（未展开审计） |

下文所有路径均相对 `phase2-comfyui\ComfyUI\`，除非另行标注。

---

## 1. ATTENTION：使用的注意力函数与完整调用链

### 1.1 结论速览

| 问题 | 结论 |
|---|---|
| DiT 中显式调用的函数 | `optimized_attention(...)`（由 `comfy.ldm.modules.attention` 导出） |
| 默认实际执行体 | `attention_basic`（`optimized_attention = attention_basic`）——**einsum + softmax，不是 SDPA** |
| 能否命中 SDPA 融合后端 | 只有切到 `attention_pytorch` 时才会，路径为 `comfy.ops.scaled_dot_product_attention` → `torch.nn.functional.scaled_dot_product_attention`，且在 `sdpa_kernel([FLASH, CUDNN, EFFICIENT, MATH], set_priority=True)` 下运行 |
| 后端切换开关 | CLI：`--use-pytorch-cross-attention` / `--use-sage-attention` / `--use-flash-attention` / `--use-ck-attention` / `--use-split-cross-attention` / `--use-quad-cross-attention`；环境变量：仅 `COMFYUI_ENABLE_MIOPEN`（与本问题无关）。**没有**控制 attention 后端的 env var（已 grep 确认 `comfy/ldm/modules/attention.py`、`comfy/ops.py`、`comfy/model_management.py` 内均无 attention 相关 env var） |
| AMD 自动开启 | `gfx1100`（7900 XTX）在自动开启名单内，但需 `aotriton_supported()` 为真且 `torch >= 2.7` |
| head_dim | 128 |
| heads | 32（inner_dim 4096 = 32 × 128） |
| Q/K/V | **三个独立的 `operations.Linear`，`bias=False`，未融合**；输入是同一个张量 `x` |

### 1.2 调用链（逐级）

```
QwenImage21TransformerBlock.forward            comfy/ldm/qwen_image21/model.py:148
  └─ Attention.forward                         comfy/ldm/qwen_image21/model.py:84-110
       └─ attn_fn(q, k, v, self.heads, preferred_attention=self.comfy_attention)
                                               comfy/ldm/qwen_image21/model.py:110
            ├─ block_causal_attention(...).attn      model.py:199-215（调用点 :213）
            └─ prefix_cached_attention(...).attn     model.py:218-225（调用点 :224）
                 └─ optimized_attention(query, key, value, heads, mask=...,
                                        transformer_options=..., preferred_attention=...)
                                               comfy/ldm/modules/attention.py:923 / 934-951
                      └─ @wrap_attn wrapper    comfy/ldm/modules/attention.py:215-253
                           ├─ preferred_attention.function（ComfyAttention 覆盖，通常为 None）:239-242
                           └─ func = attention_basic :255-256  → einsum+softmax :281-283
                                或 attention_pytorch :594-635
                                     └─ comfy.ops.scaled_dot_product_attention  comfy/ops.py:58-63
                                          └─ torch.nn.functional.scaled_dot_product_attention  comfy/ops.py:105
                                               （在 sdpa_kernel(...) 内，comfy/ops.py:92）
```

### 1.3 关键代码

`comfy/ldm/qwen_image21/model.py:17`
```python
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention
```

`comfy/ldm/qwen_image21/model.py:109-110`
```python
q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
return self.to_out[0](attn_fn(q, k, v, self.heads, preferred_attention=self.comfy_attention))
```

两个 `attn_fn` 生产点：

`comfy/ldm/qwen_image21/model.py:213`（block-causal 路径，文本段带 bool mask，图像段 mask=None）
```python
outs.append(optimized_attention(query, key, value, heads, mask=mask, transformer_options=transformer_options, preferred_attention=preferred_attention))
```

`comfy/ldm/qwen_image21/model.py:224`（prefix-KV-cache 路径，target-only query）
```python
return optimized_attention(q, k, v, heads, transformer_options=transformer_options, preferred_attention=preferred_attention)
```

函数指针的选择（导入的是模块级变量，运行时取当前值）：

`comfy/ldm/modules/attention.py:923-951`
```python
optimized_attention = attention_basic

if model_management.sage_attention_enabled():
    optimized_attention = attention_sage
elif model_management.flash_attention_enabled():
    optimized_attention = attention_flash
elif model_management.xformers_enabled():
    optimized_attention = attention_xformers
elif model_management.pytorch_attention_enabled():
    optimized_attention = attention_pytorch
else:
    ...
if model_management.comfy_kitchen_attention_enabled():
    optimized_attention = attention_comfy_kitchen_int8
```

`comfy/ldm/modules/attention.py:239-242`（`ComfyAttention` 的 checkpoint 内配置可覆盖后端；本仓库 bf16 checkpoint 中无该 key，故 `function is None`）
```python
if preferred_attention is not None:
    attention = preferred_attention.function
    if attention is not None:
        return attention(*args, **kwargs)
```

`comfy/ldm/modules/attention.py:281-283`（`attention_basic` 的真实算法：非 SDPA）
```python
if attn_precision == torch.float32:
    sim = einsum('b i d, b j d -> b i j', q.float(), k.float()) * scale
else:
    sim = einsum('b i d, b j d -> b i j', q, k) * scale
```

`comfy/ldm/modules/attention.py:614-615`（`attention_pytorch` 才走 SDPA）
```python
if SDP_BATCH_LIMIT >= b:
    out = comfy.ops.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False, **sdpa_extra)
```

`comfy/ops.py:92` / `comfy/ops.py:105`（融合后端优先级列表在此生效）
```python
with sdpa_kernel(SDPA_BACKEND_PRIORITY, set_priority=True):
    ...
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, *args, **kwargs)
```
`comfy/ops.py:70-75` 定义优先级：`FLASH_ATTENTION, CUDNN_ATTENTION, EFFICIENT_ATTENTION, MATH`；`comfy/ops.py:84-85` 对 `q.nelement() < 1024*128` 的小输入直接旁路该上下文。

### 1.4 后端开关（CLI 与自动判定）

`comfy/cli_args.py:148-153`
```python
attn_group.add_argument("--use-split-cross-attention", ...)
attn_group.add_argument("--use-quad-cross-attention", ...)
attn_group.add_argument("--use-pytorch-cross-attention", ...)
attn_group.add_argument("--use-sage-attention", ...)
attn_group.add_argument("--use-flash-attention", ...)
attn_group.add_argument("--use-ck-attention", ...)
```

`comfy/model_management.py:462-476`、`comfy/model_management.py:531-538`
```python
ENABLE_PYTORCH_ATTENTION = False
if args.use_pytorch_cross_attention:
    ENABLE_PYTORCH_ATTENTION = True
...
if args.use_split_cross_attention == False and args.use_quad_cross_attention == False:
    if aotriton_supported():  # AMD efficient attention implementation depends on aotriton.
        if torch_version_numeric >= (2, 7):
            if any((a in arch) for a in ["gfx90a", "gfx942", "gfx950", "gfx1100", ...]):
                ENABLE_PYTORCH_ATTENTION = True
```
即：在 7900 XTX（`gfx1100`）上，若 torch ≥ 2.7 且 aotriton 探测通过，默认就会走 `attention_pytorch` → SDPA；否则落在 `attention_basic`（物化 [B·H, N, N] 分数矩阵）。

### 1.5 与 Qwen-Image 1.x 的差异（旁证）

`comfy/ldm/qwen_image/model.py`（v1）同样走 `optimized_attention_masked`（:197），且 Q/K/V 先 `.transpose(1, 2)` 成 (B,H,N,D)；2.1 版改成了全程 (B,N,H,D) 不转置（`model.py:85` 注释明说）。

---

## 2. QKV 结构

### 2.1 模块名与定义

`comfy/ldm/qwen_image21/model.py:71-82`
```python
class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, eps=1e-6, dtype=None, device=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.heads = heads
        inner_dim = heads * dim_head
        self.to_q = operations.Linear(dim, inner_dim, bias=False, dtype=dtype, device=device)
        self.to_k = operations.Linear(dim, inner_dim, bias=False, dtype=dtype, device=device)
        self.to_v = operations.Linear(dim, inner_dim, bias=False, dtype=dtype, device=device)
        self.to_out = nn.ModuleList([operations.Linear(inner_dim, dim, bias=False, dtype=dtype, device=device)])
        self.norm_q = operations.RMSNorm(dim_head, eps=eps, dtype=dtype, device=device)
        self.norm_k = operations.RMSNorm(dim_head, eps=eps, dtype=dtype, device=device)
```

- **未融合**：`to_q` / `to_k` / `to_v` 是三个独立 `Linear`，全部 `bias=False`。
- `to_out` 是 `nn.ModuleList` 的单元素（权重名因此为 `to_out.0.weight`）。
- 对照：同文件的 MLP 是**融合**的（`SwiGLUFeedForward`，`self.gate_up = operations.Linear(dim, 2 * hidden_dim, ...)`，`model.py:59`）。

### 2.2 输入是否为同一张量

是。`comfy/ldm/qwen_image21/model.py:86-89`
```python
B, N, _ = x.shape
q = self.to_q(x).view(B, N, self.heads, -1)
k = self.to_k(x).view(B, N, self.heads, -1)
v = self.to_v(x).view(B, N, self.heads, -1)
```
三个投影共享同一个 `x`（`_modulated_norm(self.img_norm1, x, ...)` 的输出），无 cross-attention、无 text/image 双流：文本 + 参考图 + 目标图在 `build_sequence`（`model.py:389-417`）中已拼成单序列，Attention 是**全序列 self-attention**。

### 2.3 QK-norm 与 RoPE 的应用位置

两条互斥分支：

(a) 训练或带 `attn1_patch` 时（`model.py:91-102`）：
```python
if comfy.model_management.in_training or patches:
    q, k = self.norm_q(q), self.norm_k(k)
    ...
    q = apply_rope1(q, pe)
    k = apply_rope1(k, pe)
```

(b) 推理常规路径，融合 kernel（`model.py:104-108`）：
```python
q_scale, _, q_stream = comfy.ops.cast_bias_weight(self.norm_q, q, offloadable=True)
k_scale, _, k_stream = comfy.ops.cast_bias_weight(self.norm_k, k, offloadable=True)
q, k = comfy.quant_ops.ck.rms_rope(q, k, pe, q_scale, k_scale, self.norm_q.eps)
```
即 **RMSNorm 在 RoPE 之前**，两者在一个 fused kernel 内完成（`comfy.quant_ops.ck` = `comfy_kitchen`，`comfy/quant_ops.py:8`）。QK-norm 的维度是 `dim_head`=128，作用在最后一维（每 head 独立）。

RoPE 表由 `EmbedND` 生成：
`comfy/ldm/qwen_image21/model.py:328`
```python
self.pe_embedder = EmbedND(dim=attention_head_dim, theta=10000, axes_dim=list(axes_dims_rope))
```
`axes_dims_rope=(16, 56, 56)`（:315），和为 128 = head_dim；三轴分别是 temporal / height / width（`build_sequence` 里 `ids` 的三列，`model.py:401-410`）。
`comfy/ldm/qwen_image21/model.py:416`
```python
pe = self.pe_embedder(torch.cat(ids, dim=0).unsqueeze(0)).transpose(1, 2).contiguous()
```
形状布局为 `(1, N, 1, ...)`，与 `(B, N, H, D)` 的 q/k 广播对齐（注释 `model.py:415`）。

### 2.4 权重名与形状（block 0 实测，见第 4 节）

| 权重 key | shape | dtype | bias |
|---|---|---|---|
| `transformer_blocks.0.attn.to_q.weight` | [4096, 4096] | BF16 | 无 |
| `transformer_blocks.0.attn.to_k.weight` | [4096, 4096] | BF16 | 无 |
| `transformer_blocks.0.attn.to_v.weight` | [4096, 4096] | BF16 | 无 |
| `transformer_blocks.0.attn.to_out.0.weight` | [4096, 4096] | BF16 | 无 |
| `transformer_blocks.0.attn.norm_q.weight` | [128] | BF16 | 无 |
| `transformer_blocks.0.attn.norm_k.weight` | [128] | BF16 | 无 |

---

## 3. VAE

### 3.1 实际使用的 VAE 实现

**不是** Wan 2.1 的 `comfy/ldm/wan/vae.py` 路径，而是 **Wan 2.2 布局的 `comfy.ldm.wan.vae2_2.WanVAE`**，并以 `temporal_kernel=1` / `patch_size=1` 特化：

`comfy/sd.py:842-855`
```python
elif "decoder.middle.0.residual.0.gamma" in sd:
    wan22_layout = "decoder.upsamples.0.upsamples.0.residual.2.weight" in sd
    head = sd.get("decoder.head.2.weight", None)
    if wan22_layout and head is not None and head.ndim == 5 and head.shape[2] == 1:  # Qwen Image 2.1 VAE: Wan 2.2 layout, temporal kernel 1, no patchify, RGBA
        self.upscale_ratio = 16
        self.downscale_ratio = 16
        self.latent_channels = 64
        self.output_channels = sd["decoder.head.2.weight"].shape[0]
        self.pad_channel_value = 1.0  # opaque alpha for RGB input
        ddconfig = {"dim": sd["encoder.conv1.weight"].shape[0], "dec_dim": sd["decoder.head.0.gamma"].shape[0], "z_dim": self.latent_channels, "dim_mult": [1, 2, 4, 8, 8], "num_res_blocks": 2, "attn_scales": [], "temperal_downsample": [False, True, True, True], "dropout": 0.0, "image_channels": self.output_channels, "patch_size": 1, "temporal_kernel": 1}
        self.first_stage_model = comfy.ldm.wan.vae2_2.WanVAE(**ddconfig)
```
注意该分支**未设置** `self.latent_dim`（保持默认 2，`comfy/sd.py:513`），与 `latent_formats.QwenImage21.latent_dimensions = 2` 一致。

### 3.2 `CausalConv3d` 类

定义在 `comfy/ldm/wan/vae.py:16-47`（`vae2_2.py:9` 从 `.vae` 导入复用）：

```python
class CausalConv3d(ops.Conv3d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = 2 * self.padding[0]
        self.padding = (0, self.padding[1], self.padding[2])

    def forward(self, x, cache_x=None, cache_list=None, cache_idx=None):
        ...
        if cache_x is None and x.shape[2] == 1:
            #Fast path - the op will pad for use by truncating the weight
            #and save math on a pile of zeros.
            return super().forward(x, autopad="causal_zero")
```

### 3.3 kernel = (1, 3, 3)：来自 `conv3x3` + `temporal_kernel=1`

`comfy/ldm/wan/vae2_2.py:146-147`
```python
def conv3x3(in_dim, out_dim, temporal_kernel=3):
    return CausalConv3d(in_dim, out_dim, (temporal_kernel, 3, 3), padding=(temporal_kernel // 2, 1, 1))
```
当 `temporal_kernel=1` 时：kernel = `(1, 3, 3)`，padding = `(0, 1, 1)`。因此 `CausalConv3d.__init__` 中 `self._padding = 2 * 0 = 0`，`forward` 里的时间维 zero-pad 分支整体被跳过（`vae.py:36` 的 `if self._padding > 0`）。

Decoder 中所有 `CausalConv3d` 均由 `conv3x3` 构造：`vae2_2.py:566`（`self.conv1 = conv3x3(z_dim, dims[0], temporal_kernel)`）、`vae2_2.py:596`（head 的最后一层）、以及 `ResidualBlock` 内的 `vae2_2.py:161` / `:165`。权重实测形状印证：`decoder.conv1.weight = [1152, 64, 1, 3, 3]`、`decoder.head.2.weight = [4, 144, 1, 3, 3]`。

### 3.4 T = 1（单帧）从哪里产生

`comfy/ldm/wan/vae2_2.py:741-744`
```python
def decode(self, z):
    if z.ndim == 4:
        out = self.decoder(self.conv2(z.unsqueeze(2)), first_chunk=True)
        return unpatchify(out, patch_size=self.patch_size).squeeze(2)
```
文生图/图生图路径下 latent 是 4D `(B, 64, H/16, W/16)` → `unsqueeze(2)` 得到 `T = 1`，且 `feat_cache=None`，于是每一个 `CausalConv3d` 都命中 `vae.py:31-34` 的 fast path。`patch_size=1` 使 `patchify/unpatchify` 变成恒等（`vae2_2.py:199-200`、`:218-219`）。

### 3.5 现有的"特化"程度（关键结论）

| 已有特化 | 位置 | 说明 |
|---|---|---|
| 时间 padding 折叠进 `_padding` | `wan/vae.py:23-24` | `tk=1` 时恒为 0，时间维 zero-pad 完全不执行 |
| `x.shape[2] == 1` 且无 cache 的 fast path | `wan/vae.py:31-34` | 转调 `super().forward(x, autopad="causal_zero")` |
| `autopad="causal_zero"` 权重时间维截断 | `comfy/ops.py:678-679` | `weight = weight[:, :, -input.shape[2]:, :, :]`；对 `tk=1` 等价于 `weight[:, :, -1:, :, :]`，是 **no-op** |
| 大张量按行切条 | `wan/vae2_2.py:124-143`（`strip_apply`） | 只切 H 维，与 T 无关 |
| 空间 resample 走 2D | `wan/vae2_2.py:32-42`、`:99-104` | `ops.Conv2d` + `rearrange("b c t h w -> (b t) c h w")`，但仅限 resample 的 3×3 空间卷积 |

**未发现**任何把 `Conv3d(kernel=(1,3,3))` 在 `T==1` 时改写为 `Conv2d` 的特化。对 `comfy/` 全树 grep `autopad` / `x.shape[2] == 1`，除上表几处外仅命中 `comfy/ldm/cogvideo/vae.py:50`（CogVideoX VAE 的同型 fast path，与 Qwen-Image 2.1 无关）。也就是说：即便 `T = 1`、时间核为 1，走的仍是 `torch.nn.Conv3d`（5D 输入），后端为 cudnn/MIOpen 的 3D 卷积。

### 3.6 Decoder 入口点

`comfy/sd.py:1294-1300`（VAE 外壳，先把 5D latent 挤成 4D）
```python
def decode(self, samples_in, vae_options={}):
    ...
    if self.latent_dim == 2 and samples_in.ndim == 5:
        samples_in = samples_in[:, :, 0]
```
`comfy/sd.py:1330`
```python
out = self.first_stage_model.decode(samples, **vae_options).to(device=self.output_device, dtype=self.vae_output_dtype(), copy=True)
```
→ `WanVAE.decode`（`wan/vae2_2.py:741`）→ `self.decoder(...)` = `Decoder3d.forward`（`wan/vae2_2.py:599`）→ 首层 `self.conv1`（`vae2_2.py:566`，即 `decoder.conv1.weight [1152, 64, 1, 3, 3]`）。

补充：`Decoder3d.middle` 内嵌的 `AttentionBlock`（`wan/vae.py:184-212`）用的是 `ops.Conv2d` 与**融合**的 `to_qkv`（`vae.py:195`），单头、在 `(b t)` 折叠后的 2D 上做 `vae_attention()`；与 DiT 的三独立投影结构不同。

---

## 4. WEIGHTS（只读 safetensors header）

### 4.1 读取方法

每个文件仅读前 8 字节（little-endian `uint64` = header JSON 字节长度），再读该长度的 JSON；**未映射、未加载任何张量数据**。

- `qwen_image_2.1_bf16.safetensors`：header 31,136 字节，266 个 key，`__metadata__` 为 `{"format":"pt"}`
- `qwen_image_2.1_vae_bf16.safetensors`：header 28,872 字节，238 个 key，`__metadata__` 含 `modelspec.architecture = qwen_image_2.1_vae`

### 4.2 一个 transformer block 的 attention 投影（block 0）

| key | dtype | shape | 备注 |
|---|---|---|---|
| `transformer_blocks.0.attn.to_q.weight` | BF16 | `[4096, 4096]` | `[out, in]` |
| `transformer_blocks.0.attn.to_k.weight` | BF16 | `[4096, 4096]` | |
| `transformer_blocks.0.attn.to_v.weight` | BF16 | `[4096, 4096]` | |
| `transformer_blocks.0.attn.to_out.0.weight` | BF16 | `[4096, 4096]` | |
| `transformer_blocks.0.attn.norm_q.weight` | BF16 | `[128]` | RMSNorm，QK-norm |
| `transformer_blocks.0.attn.norm_k.weight` | BF16 | `[128]` | |
| `transformer_blocks.0.img_mlp.gate_up.weight` | BF16 | `[24576, 4096]` | 融合 gate+up，24576 = 2 × 3 × 4096 |
| `transformer_blocks.0.img_mlp.out.weight` | BF16 | `[4096, 12288]` | |

**bias 缺失**：266 个 key 中以 `.bias` 结尾者为 **0 个**（全模型 `bias=False`，与 `model.py:77-80` 一致）。

### 4.3 顶层（非 block）关键张量

| key | dtype | shape |
|---|---|---|
| `img_in.weight` | BF16 | `[4096, 64]` |
| `proj_out.weight` | BF16 | `[64, 4096]` |
| `txt_in.text_norm.weight` | BF16 | `[4096]` |
| `txt_in.in_layer.weight` | BF16 | `[4096, 4096]` |
| `txt_in.out_layer.weight` | BF16 | `[4096, 4096]` |
| `modulation.1.weight` | BF16 | `[16384, 4096]`（4 × inner_dim） |
| `norm_out.linear.weight` | BF16 | `[4096, 4096]` |
| `time_text_embed.timestep_embedder.linear_1.weight` | BF16 | `[4096, 256]` |
| `time_text_embed.timestep_embedder.linear_2.weight` | BF16 | `[4096, 4096]` |

### 4.4 VAE decoder 的首个卷积

| key | dtype | shape | 备注 |
|---|---|---|---|
| `decoder.conv1.weight` | BF16 | `[1152, 64, 1, 3, 3]` | **首个卷积**：out=1152, in=64(z_dim), kernel `(1,3,3)` |
| `decoder.conv1.bias` | BF16 | `[1152]` | 有 bias |
| `decoder.head.2.weight` | BF16 | `[4, 144, 1, 3, 3]` | 输出 4 通道（RGBA） |
| `decoder.head.2.bias` | BF16 | `[4]` | |
| `decoder.head.0.gamma` | BF16 | `[144, 1, 1, 1]` | RMS_norm |
| `conv2.weight` | BF16 | `[64, 64, 1, 1, 1]` | `WanVAE.conv2`（decode 前） |
| `conv1.weight` | BF16 | `[128, 128, 1, 1, 1]` | `WanVAE.conv1`（encode 后，z_dim*2=128） |
| `decoder.middle.1.to_qkv.bias` | BF16 | 见文件 | VAE `AttentionBlock` 的融合 qkv |

### 4.5 dtype 结论

- **BF16 DiT 权重的 dtype = `BF16`**：266 个 key 的 dtype 集合为 `{BF16}`，无 F32/F16 混入。
- VAE bf16 文件同样全为 `BF16`（238 key）。
- 量化变体 `qwen_image_2.1_int8_convrot.safetensors`（649 key）：线性权重为 `I8`，配 `F32` 的 `*.weight_scale`（如 `transformer_blocks.0.attn.to_q.weight_scale` shape `[4096, 1]`）与 `U8` 的 `*.comfy_quant`（shape `[72]`）；`norm_q/norm_k` 仍为 BF16。

---

## 5. 模型配置

### 5.1 代码默认值（`comfy/ldm/qwen_image21/model.py:305-322`）

```python
class QwenImage21Transformer2DModel(nn.Module):
    def __init__(
        self,
        in_channels=64,
        out_channels=64,
        num_layers=32,
        attention_head_dim=128,
        num_attention_heads=32,
        context_in_dim=4096,
        mlp_ratio=3,
        axes_dims_rope=(16, 56, 56),
        eps=1e-6,
        fused_mlp=True,
        ...
```

### 5.2 由 checkpoint 反推（`comfy/model_detection.py:985-1004`）

```python
head_dim = state_dict['{}transformer_blocks.0.attn.norm_q.weight'.format(key_prefix)].shape[0]
inner_dim = state_dict['{}img_in.weight'.format(key_prefix)].shape[0]
dit_config["in_channels"] = state_dict['{}img_in.weight'.format(key_prefix)].shape[1]
dit_config["out_channels"] = state_dict['{}proj_out.weight'.format(key_prefix)].shape[0]
dit_config["num_layers"] = count_blocks(state_dict_keys, '{}transformer_blocks.'.format(key_prefix) + '{}.')
dit_config["attention_head_dim"] = head_dim
dit_config["num_attention_heads"] = inner_dim // head_dim
dit_config["context_in_dim"] = state_dict['{}txt_in.text_norm.weight'.format(key_prefix)].shape[0]
```

### 5.3 汇总（代码默认 ⊕ checkpoint 实测，二者一致）

| 项 | 值 | 来源 |
|---|---|---|
| hidden size（`inner_dim`） | 4096 | `img_in.weight [4096,64]`；`model.py:326` |
| layers（`num_layers`） | 32（`transformer_blocks.0`…`.31`） | header 实测 32 个 block |
| attention heads | 32 | `4096 // 128`（`model_detection.py:995`） |
| head_dim | 128 | `norm_q.weight [128]` |
| in_channels | 64 | `img_in.weight [4096,64]` |
| out_channels | 64 | `proj_out.weight [64,4096]` |
| context_in_dim | 4096 | `txt_in.text_norm.weight [4096]`（Qwen3-VL-8B hidden） |
| mlp_ratio | 3 | `gate_up [24576,4096]` → 24576/2/4096 = 3 |
| `axes_dims_rope` | `(16, 56, 56)`（和 = 128） | `model.py:315` |
| `eps` | 1e-6 | `model.py:316` |
| 采样 | `shift = 0.69`、`multiplier = 1.0` | `supported_models.py:2163-2166` |
| latent | 64 ch、16× 空间下采样、2D | `latent_formats.py:957-961` |
| VAE 结构 | `dim=128`（encoder）/ `dec_dim=144` / `z_dim=64` / `dim_mult=[1,2,4,8,8]` | `sd.py:851` + header |

---

## 6. 对 QIR-XTX-1.0 的直接影响（基于以上证据）

1. **注意力不是默认 SDPA**：`optimized_attention = attention_basic`（`attention.py:923`）会 `einsum` 出 `[B·H, N, N]` 的分数矩阵（`:281-283`），在 1024² 图（N ≈ 4096 + 文本/参考 token）下显存与带宽都远高于融合后端。要命中 SDPA flash/efficient，必须走 `attention_pytorch`：显式 `--use-pytorch-cross-attention`，或依赖 gfx1100 的自动开启（`model_management.py:531-538`，需 aotriton 探测通过）。
2. **DiT 侧无 GQA、无 fused QKV**：三个 4096×4096 BF16 GEMM 独立执行，bias 全无，QK-norm 与 RoPE 已被 `rms_rope` 融合（`model.py:106`）——这是一处已经存在的算子融合。
3. **VAE 侧存在明确的优化空白**：`decoder.conv1` 是 `[1152, 64, 1, 3, 3]` 的 `Conv3d`，输入 `T = 1`（`vae2_2.py:743`），但代码只做了 `autopad="causal_zero"` 的权重切片（对 `tk=1` 是 no-op，`ops.py:678-679`），**没有**把 5D `Conv3d` 降级为 4D `Conv2d`。这是 XTX 上 VAE decode 的潜在加速点（需另行实现，本次审计不修改源码）。
4. **文本段带 bool mask**（`model.py:402`），走 SDPA 时该 mask 会被透传（`attention.py:603-615`），融合后端是否接受取决于 torch 的后端选择器。

---

## 7. Verification（逐条 claim → file:line）

| # | Claim | 位置 | 原文（短引） |
|---|---|---|---|
| 1 | DiT 导入并使用 `optimized_attention` | `comfy/ldm/qwen_image21/model.py:17` | `... ComfyAttention, optimized_attention` |
| 2 | Attention 输出经 `attn_fn` 后接 `to_out[0]` | `comfy/ldm/qwen_image21/model.py:110` | `self.to_out[0](attn_fn(q, k, v, self.heads, ...))` |
| 3 | block-causal 路径调用 `optimized_attention` | `comfy/ldm/qwen_image21/model.py:213` | `outs.append(optimized_attention(query, key, value, heads, mask=mask, ...))` |
| 4 | prefix-cache 路径调用 `optimized_attention` | `comfy/ldm/qwen_image21/model.py:224` | `return optimized_attention(q, k, v, heads, ...)` |
| 5 | `attn_fn` 在 block 循环中二选一 | `comfy/ldm/qwen_image21/model.py:483,485` | `attn_fn = prefix_cached_attention(...)` / `attn_fn = block_causal_attention(segments, transformer_options, cache, i, prefix_len)` |
| 6 | 默认后端是 `attention_basic` | `comfy/ldm/modules/attention.py:923` | `optimized_attention = attention_basic` |
| 7 | 各 flag 的后端分派顺序 | `comfy/ldm/modules/attention.py:925-951` | `elif model_management.pytorch_attention_enabled():` |
| 8 | `ComfyAttention` checkpoint 配置可覆盖后端 | `comfy/ldm/modules/attention.py:239-242` | `attention = preferred_attention.function` |
| 9 | `attention_basic` 用 einsum + softmax（非 SDPA） | `comfy/ldm/modules/attention.py:281-283` | `sim = einsum('b i d, b j d -> b i j', q, k) * scale` |
| 10 | `attention_pytorch` 走 `comfy.ops.scaled_dot_product_attention` | `comfy/ldm/modules/attention.py:615` | `out = comfy.ops.scaled_dot_product_attention(q, k, v, attn_mask=mask, ...)` |
| 11 | 该 wrapper 最终调 `F.scaled_dot_product_attention` | `comfy/ops.py:58-63` | `return torch.nn.functional.scaled_dot_product_attention(q, k, v, *args, **kwargs)` |
| 12 | 在 `sdpa_kernel` 优先级上下文中执行 | `comfy/ops.py:92` / `comfy/ops.py:70-75` | `with sdpa_kernel(SDPA_BACKEND_PRIORITY, set_priority=True):` |
| 13 | 小输入旁路优先级上下文 | `comfy/ops.py:84-85` | `if q.nelement() < 1024 * 128:` |
| 14 | CLI flag 名称 | `comfy/cli_args.py:148-153` | `--use-pytorch-cross-attention` 等 |
| 15 | AMD gfx1100 自动开启 pytorch attention | `comfy/model_management.py:531-538` | `ENABLE_PYTORCH_ATTENTION = True` |
| 16 | Q/K/V 为三个独立 Linear、bias=False | `comfy/ldm/qwen_image21/model.py:77-79` | `self.to_q = operations.Linear(dim, inner_dim, bias=False, ...)` |
| 17 | Q/K/V 输入为同一张量 | `comfy/ldm/qwen_image21/model.py:87-89` | `q = self.to_q(x).view(B, N, self.heads, -1)` |
| 18 | QK-norm 为 `RMSNorm(dim_head)` | `comfy/ldm/qwen_image21/model.py:81-82` | `self.norm_q = operations.RMSNorm(dim_head, eps=eps, ...)` |
| 19 | RoPE 在 norm 之后（训练/patch 分支） | `comfy/ldm/qwen_image21/model.py:92,101-102` | `q, k = self.norm_q(q), self.norm_k(k)` / `q = apply_rope1(q, pe)` |
| 20 | 推理路径用融合 `rms_rope`（norm+rope 一次完成） | `comfy/ldm/qwen_image21/model.py:106` | `q, k = comfy.quant_ops.ck.rms_rope(q, k, pe, q_scale, k_scale, ...)` |
| 21 | 布局 (B,N,H,D) 不转置 | `comfy/ldm/qwen_image21/model.py:85` | `# (B, N, H, D) throughout: no transposes, ...` |
| 22 | RoPE 轴划分 (16,56,56)，theta=10000 | `comfy/ldm/qwen_image21/model.py:315,328` | `self.pe_embedder = EmbedND(dim=attention_head_dim, theta=10000, ...)` |
| 23 | Qwen-Image 2.1 的 VAE 是 `wan.vae2_2.WanVAE` | `comfy/sd.py:845-852` | `self.first_stage_model = comfy.ldm.wan.vae2_2.WanVAE(**ddconfig)` |
| 24 | VAE 配置 `temporal_kernel=1` / `patch_size=1` / 64 通道 / 16× | `comfy/sd.py:846-851` | `... "patch_size": 1, "temporal_kernel": 1}` |
| 25 | `CausalConv3d` 定义与 `_padding` 折叠 | `comfy/ldm/wan/vae.py:16-24` | `self._padding = 2 * self.padding[0]` |
| 26 | T==1 且无 cache 的 fast path | `comfy/ldm/wan/vae.py:31-34` | `return super().forward(x, autopad="causal_zero")` |
| 27 | `autopad` 只在 ops 层截断权重时间维 | `comfy/ops.py:677-686` | `weight = weight[:, :, -input.shape[2]:, :, :]` |
| 28 | kernel=(1,3,3) 来自 `conv3x3` + tk=1 | `comfy/ldm/wan/vae2_2.py:146-147` | `return CausalConv3d(in_dim, out_dim, (temporal_kernel, 3, 3), padding=(temporal_kernel // 2, 1, 1))` |
| 29 | Decoder 首层 `self.conv1 = conv3x3(z_dim, dims[0], temporal_kernel)` | `comfy/ldm/wan/vae2_2.py:566` | 同左 |
| 30 | 图像路径 `unsqueeze(2)` 产生 T=1 | `comfy/ldm/wan/vae2_2.py:741-744` | `out = self.decoder(self.conv2(z.unsqueeze(2)), first_chunk=True)` |
| 31 | VAE 外壳 decode 先把 5D 挤成 4D，再调 `first_stage_model.decode` | `comfy/sd.py:1298-1299,1330` | `out = self.first_stage_model.decode(samples, **vae_options)...` |
| 32 | VAE `AttentionBlock` 用融合 `to_qkv` | `comfy/ldm/wan/vae.py:195-206` | `self.to_qkv = ops.Conv2d(dim, dim * 3, 1)` |
| 33 | DiT 权重全 BF16、无 bias | 权重 header `qwen_image_2.1_bf16.safetensors` | `transformer_blocks.0.attn.to_q.weight` → `BF16` / `[4096,4096]`；266 key 中 0 个 `.bias` |
| 34 | VAE 首卷积形状 [1152,64,1,3,3] | VAE header `qwen_image_2.1_vae_bf16.safetensors` | `decoder.conv1.weight` → `BF16` / `[1152,64,1,3,3]` |
| 35 | latent 64 通道 / 16× / 2D | `comfy/latent_formats.py:957-961` | `latent_channels = 64` / `spacial_downscale_ratio = 16` |
| 36 | 配置由 checkpoint 反推 | `comfy/model_detection.py:985-1004` | `dit_config["num_attention_heads"] = inner_dim // head_dim` |
| 37 | `image_model` 注册为 `qwen_image21` | `comfy/supported_models.py:2157-2160` | `image_model` = `qwen_image21` |
| 38 | 模型类绑定到 `QwenImage21Transformer2DModel` | `comfy/model_base.py:2779-2781` | `unet_model=comfy.ldm.qwen_image21.model.QwenImage21Transformer2DModel` |
| 39 | 采样 `shift = 0.69` | `comfy/supported_models.py:2163-2166` | `shift` = `0.69` |
| 40 | 文本段 bool mask 生成 | `comfy/ldm/qwen_image21/model.py:402` | `segments.append((length, length + n, torch.ones((n, length + n), dtype=torch.bool, device=x.device).tril(length)))` |

---

## 8. 复现命令（只读）

```powershell
# 1) 版本
cd C:\Users\Rocm\Desktop\image\phase2-comfyui\ComfyUI; git rev-parse HEAD

# 2) 只读 safetensors header（前 8 字节为 u64 LE 长度）
$p = "C:\Users\Rocm\Desktop\image\weights\comfyui-split\diffusion_models\qwen_image_2.1_bf16.safetensors"
$fs = [System.IO.File]::OpenRead($p)
$b = New-Object byte[] 8; [void]$fs.Read($b, 0, 8)
$n = [System.BitConverter]::ToUInt64($b, 0)
$h = New-Object byte[] $n; [void]$fs.Read($h, 0, $n)
[System.Text.Encoding]::UTF8.GetString($h) | ConvertFrom-Json | ConvertTo-Json -Depth 3
$fs.Close()
```

---

_审计人：model-audit（子代理）· 只读审计，未运行 GPU 代码，未改动源码树_
