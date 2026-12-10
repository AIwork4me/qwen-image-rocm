# X04 — BF16 Attention Backend RCA (Windows native, ROCm 7.14.1)

**Scope:** physical RX 7900 XTX (gfx1100), torch 2.12.0+rocm7.14.1, ComfyUI 0.43.0 (commit b5a4321).
**Missing contract:** ROCm 10.2 was not installed, so this is `ROCM7141` evidence. No claim is made about 10.2 behaviour.

## 1. What the model actually calls

Source audit (`docs/qir-xtx-1.0/research/model_source/QWEN_IMAGE_SOURCE_AUDIT.md`):

* `QwenImage21TransformerBlock` → `Attention.forward` → `block_causal_attention` / `prefix_cached_attention` → `optimized_attention` (model.py:110/148/199/213/224).
* Default ComfyUI attention is **not SDPA**: `optimized_attention = attention_basic` (einsum + softmax, attention.py:255-283) unless `--use-pytorch-cross-attention` (or an auto-detection path) switches it.
* Head count 32, head_dim 128, hidden 4096, Q/K/V are three independent bias-free `Linear(4096,4096)`.
* The sequence is split into *block-causal segments*; a full 16k×16k score matrix is never formed by design.

## 2. Fused SDPA backends are non-functional on this stack

Measured with `torch.nn.attention.sdpa_kernel` (bf16, H=8, D=64), three shapes:

| Backend | 1×4×128×64 | 2×8×1024×64 | 1×8×4096×64 | Result |
|---|---|---|---|---|
| MATH | PASS | PASS | PASS | finite output |
| EFFICIENT_ATTENTION | FAIL | FAIL | FAIL | `hipErrorInvalidValue` |
| FLASH_ATTENTION | FAIL | FAIL | FAIL | `hipErrorInvalidValue` |
| CUDNN_ATTENTION | no kernel | no kernel | no kernel | `No available kernel` |

* `aotriton_v2.dll` and `aotriton.images` **are present** under `torch/lib`.
* Setting `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` does **not** change the outcome.
* The failure is not shape-specific: it reproduces at the smallest legal shape (1×4×128×64).
* Kernel-level identity could not be established: the ROCm profiler on Windows reports only ATen ops, not HIP kernel names. Evidence level is therefore **API-level**, not ISA-level.

**Interpretation (hypothesis, not confirmed root cause):** the Windows ROCm wheel ships AOTriton but the SDPA dispatch reaches a kernel launch that the runtime rejects; this is consistent with a backend not built/registered for this Windows target. It is *not* proven to be an AOTriton bug.

## 3. Attention operator cost and the memory wall

Full-matrix attention (fp32 scores, the `attention_basic` pattern) vs `SDPA(MATH)`, bf16, H=32, D=128:

| S | einsum fp32 ms | SDPA math ms | raw bytes equal | peak alloc (einsum) | status |
|---:|---:|---:|---|---:|---|
| 4096 | 79.3 | 88.5 | **false** (11,670 elems differ, max 4.9e-4) | 4.68 GB | measured |
| 8160 | 2185.7 | 1372.4 | **false** (25,631 elems, max 4.9e-4) | 17.73 GB | measured |
| 12288 | — | — | — | — | **OOM** (18.00 GiB request, 0 free) |
| 16384 | — | — | — | — | **OOM** (32.00 GiB request) |

So the naive path cannot represent 2048² (16384 tokens) at all on 24 GB. The model still runs 2048² because it uses segmented attention — further evidence that the production path is not the naive einsum.

A second, independent finding from the same run: PyTorch logged

```
bgemm_internal_cublaslt error: HIPBLAS_STATUS_NOT_SUPPORTED ... m 12288 n 12288 k 128 ...
Will attempt to recover by calling cublas instead
```

hipBLASLt does not support this bmm shape on this build; PyTorch falls back. The fallback path is **not established** (rocBLAS BF16 GEMM is itself `not_implemented`, see X03).

## 4. Verdict

| Candidate | Status |
|---|---|
| AT00 stock SDPA | MATH only |
| AT01 AOTriton | **FAIL** (hipErrorInvalidValue) |
| AT02 Flash Attention package | UNSUPPORTED (not installed) |
| AT03 Composable Kernel backend | NOT_EXPOSED through this torch build |
| AT04 other exact attention | none qualified |
| AT05 Q/K/V layout | not attempted (no exact backend to compare) |
| AT06 prefix KV copy | not attempted |
| AT07 workspace | not attempted |

**No EXACT attention acceleration is admitted.** The negative result is reproducible and the failing shapes are recorded. The 2048² run's 355 s wall time is consistent with the absence of any fused attention kernel, but the exact attribution (attention vs GEMM vs VAE) is `NOT_ESTABLISHED` because no per-phase timing was captured.
