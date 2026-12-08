# BF16 Fused QKV — Source RCA (Q30 corrected)

**GPU result: NOT_RUN (compute queue wedged).** Source and CPU algebra only.

## Actual Qwen-Image 2.1 BF16 attention

File: `ComfyUI/comfy/ldm/qwen_image21/model.py` (pinned ComfyUI
`b5a432157de6b8884f81104cd02926adf4d597e4`).

```python
self.to_q = operations.Linear(dim, inner_dim, bias=False, ...)
self.to_k = operations.Linear(dim, inner_dim, bias=False, ...)
self.to_v = operations.Linear(dim, inner_dim, bias=False, ...)
self.to_out = nn.ModuleList([operations.Linear(inner_dim, dim, bias=False, ...)])
```

- Same input `x` for Q/K/V; no bias; no weight patching on the base path.
- `inner_dim = 4096`, `dim = 4096`; 32 transformer blocks.
- The model uses `x.view(B, N, heads, -1)` after each projection. A fused
  output slice must remain view-compatible or pay an explicit contiguous copy.
- Q/K RMSNorm and RoPE happen **after** the projection; they are not part of
  the fused GEMM.
- Attention backend is selected later (`optimized_attention` / `ComfyAttention`);
  it does not change the projection GEMM math.
- The base safetensors has no `.bias` tensor at all (265 tensors, 0 bias).

## Fusion formulation

```text
W_qkv = concat(W_q, W_k, W_v, dim=0)        # (12288, 4096)
[Q, K, V] = X @ W_qkv.T                     # X (M, 4096)
```

The concat and split are exact BF16 bit copies. The CPU algebra oracle
(`BF16_FUSED_QKV_CPU_ORACLE.json`) proves weight-bit identity and
separate-vs-fused bitwise equality in a single-round FP32-accumulation CPU
reference. It does **not** prove that the GPU N=12288 kernel uses the same
reduction order as the three N=4096 kernels.

## Safety

- Do not release the original Q/K/V weights; the lifecycle (reload, offload,
  dynamic patch, LoRA, worker restart) is not established.
- Fused QKV is research-only until a GPU exact + full DiT + residency gate.
