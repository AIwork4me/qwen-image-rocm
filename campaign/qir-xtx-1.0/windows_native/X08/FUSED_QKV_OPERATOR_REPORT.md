# X08 — BF16 Fused QKV (Windows native, ROCm 7.14.1)

## Source facts

* `to_q/to_k/to_v = Linear(4096,4096,bias=False)` (model.py:77-79); all three consume the **same** tensor `x` (model.py:87-89). Fusion is semantically legal.
* Real weights read from `qwen_image_2.1_bf16.safetensors` (`transformer_blocks.0.attn.*`, BF16, 4096×4096 each). 32 blocks.
* Model-wide extra weight if both original and fused copies are resident: 3×4096×4096×2×32 = **3.22 GB**.

## Operator measurement (real weights, random activation)

| M | three GEMMs ms | fused GEMM ms | speedup | Q exact | K exact | V exact | max abs (Q) |
|---:|---:|---:|---:|---|---|---|---:|
| 4096 | 4.823 | 4.381 | 1.101× | no | no | no | 0.125 |
| 8160 | 9.159 | 9.094 | 1.007× | **yes** | no | no | 0 |
| 12288 | 13.614 | 13.591 | 1.002× | **yes** | no | no | 0 |
| 16384 | 18.162 | 17.883 | 1.016× | **yes** | no | no | 0 |

## Verdict

* **Not byte-exact**: Q happens to match for M ≥ 8160 (the first 4096 output columns), but K and V differ. The new N=12288 GEMM does not inherit the numerical identity of the three N=4096 GEMMs. Per the mission contract this is `NOT_ADMITTED_EXACT`.
* **No meaningful speedup**: 1.00–1.10× at operator level. At M=4096 the fused path is faster but numerically wrong; at the shapes that matter (8160–16384) the gain is ≤1.6%.
* **Memory cost**: +3.22 GB model-wide for the fused copy, on a device already spilling 4.4–4.7 GiB into shared memory.
* No split/contiguous copy cost is included in the 1.00–1.10× (slices are views), so the end-to-end gain would be no larger.

**Status:** `REJECTED` on exactness, gain and memory simultaneously. The historical "fused QKV" hypothesis is not confirmed on this stack.
