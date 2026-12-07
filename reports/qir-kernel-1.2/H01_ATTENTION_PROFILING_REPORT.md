# H01 — High-resolution Attention Profiling & Roofline

Status: **PASS**. Real traces, no synthetic shape inference.

## Architecture (A1)

`comfy/ldm/qwen_image21/model.py` (32 single-stream blocks, 32 heads × 128):

* every block projects Q/K/V from the full stream; `prefix_len = text + references`;
* step 0 computes the prefix rows through each block with `block_causal_attention`
  (dense causal mask) and caches their K/V, then the image rows with
  `prefix_cached_attention` over `[prefix, image]` (no mask);
* cached steps run image queries only, K/V = cached prefix + current image K/V;
* Q/K receive RMSNorm + RoPE before attention; blocks 1–31 use
  `attention_comfy_kitchen_int8`, block 0 has no checkpoint config and stays on
  AOTriton BF16 flash. The checkpoint tensor
  `transformer_blocks.{1..31}.attn.comfy_attention.config` contains
  `{"attention": "comfy_kitchen_int8"}`; block 0 has none. Verified by dispatch
  trace (`preferred` field of every call).

## Real shapes (A2)

All 8 steps at 512/768/1024/1536/2048 were traced; full inventory in
`ATTENTION_SHAPE_INVENTORY.csv`. Dominant shapes:

| resolution | tokens | prefix | cached Q | cached K/V | first-step calls |
|---|---:|---:|---:|---:|---:|
| 512² | 1024 | 52 | 1024 | 1076 | 64 |
| 768² | 2304 | 52 | 2304 | 2356 | 64 |
| 1024² | 4096 | 52 | 4096 | 4148 | 64 |
| 1536² | 9216 | 52 | 9216 | 9268 | 64 |
| 2048² | 16384 | 52 | 16384 | 16436 | 64 |
| 1024×768 | 3072 | 52 | 3072 | 3124 | 64 |

Cached steps issue 32 attention calls (1 flash + 31 INT8); the first step issues
64 (prefix + target per block). The INT8 path consumes `(B,N,H*D)` tensors
(`1x16384x4096` at 2048²) with `MaskMode::kNone` and CTA_K=64.

## Kernel-level hotspot (fresh torch profiler, 2048² cached step, QIR-SAFE 1.1)

| component | calls | device ms | % of 5008 ms step |
|---|---:|---:|---:|
| INT8 attention (31 blocks) | 31 | **1782.36** | 35.6% |
| BF16 block-0 flash | 1 | **279.21** | 5.6% |
| Q/K/V quantization (ConvRot) | 31 | 108.0 | 2.2% |
| K/V concat + copies | 74 | 50.7 | 1.0% |
| RMSNorm+RoPE | 32 | 36.4 | 0.7% |
| **attention total** | 32 | **2061.6** | **41.2%** |

At 1024² the same accounting gives **130.7 ms / 15.0%** (INT8 116.8 + flash 13.9).
`attention` is 14.95% → 41.2% because image tokens grow 4× (4096→16384) while
attention work grows 16× and GEMM work 4×. The QIR-1.1 "38.8%" was measured on
the pre-fusion baseline step (2005/5170) and understates the safe-profile share.

## Roofline (A3)

* INT8 attention: 136.77 TFLOP (31 blocks, QK+PV) / 1.782 s = **76.74 TOPS**.
* Issued-MMA ceiling on this device: 100.1 TOPS (pure), 94.2 TOPS LDS-fed,
  90.3 TOPS real-shape GEMM → attention is at **76.6% / 81.4% / 85.0%**.
* Floor for blocks 1–31: 1366 ms (issue) / 1452 ms (LDS-fed) / 1515 ms
  (real-GEMM rate). The **≤1500 ms** stage target therefore requires ≥91% of
  the real-GEMM rate; **≤1000 ms is physically impossible** in INT8 on gfx1100.
* Block 0 BF16 flash: 15.9–20.1 TFLOPS, i.e. far below the 100 TOPS BF16 issue
  ceiling; it is a real opportunity but not bitwise-replaceable.

## First vs cached step

The first step's target attention is unmasked (prefix and target are split), so
its INT8 kernel time equals the cached step (1783.5 ms across 62 calls,
including the 52-query prefix calls at ~0.1 ms each). First-step flash totals
219 ms vs 279 ms in the cached-step profile (a run-state effect, not a shape
effect; the shapes are identical). The 52-query prefix flash pass costs ~25 ms
per call on its first invocation (kernel setup/first-use), ~50 ms per
generation — a fixed first-step overhead, not a steady-state cost.

## Best three sub-stages to attack

1. INT8 attention kernel occupancy/schedule (76.7 → up to ~85–90 TOPS) → H02.
2. Block-0 BF16 flash (15–20 TFLOPS) → H04 (not Tier-S replaceable).
3. Quantization + copies (159 ms/step, 3.2%) → H03 fusion opportunities.

All hypotheses were registered in `ATTENTION_HYPOTHESIS_REGISTRY.jsonl` before
the H02 measurements; rejected hypotheses are kept.
