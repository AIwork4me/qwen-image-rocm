# Q05 — Layout-aware Attention & Zero-copy QKV RCA

## 1. Source layout in the frozen path

ComfyUI 0.43.0 `qwen_image21/model.py` keeps Q/K/V as `(B, N, H, D)`:

```python
q = self.to_q(x).view(B, N, self.heads, -1)
k = self.to_k(x).view(B, N, self.heads, -1)
v = self.to_v(x).view(B, N, self.heads, -1)
...
return self.to_out[0](attn_fn(q, k, v, self.heads, ...))
```

The Linear outputs are contiguous `(B,N,H,D)`. `attention_pytorch` then
transposes to `(B,H,N,D)` for SDPA, which is a strided view. Cached steps also
concatenate the prefix K/V with the new target K/V
(`prefix_cached_attention`), producing a contiguous `(B, KV, H, D)` tensor
before the transpose.

The U-05 historical evidence (default SDPA) showed a large layout-cliff at
high resolution. That evidence is for an older/different path; it cannot be
assumed for the current ComfyUI 0.43.0 BF16 path.

## 2. Measured arms

`benchmarks/hip_event_profiler.py attention` measures, with HIP events:

| arm | Q | K/V |
|---|---|---|
| L0 | original `(B,H,N,D)` strided view | original strided view |
| L2 | original Q | contiguous K/V |
| L3 | contiguous Q/K/V | contiguous K/V |

Each arm is measured with the SDPA priority (flash → efficient → math) and with
explicit backends where supported. Copy bytes are reported by
`layout_dispatch.py`; a copy is never hidden inside "attention time".

## 3. Results (physical, copy cost included)

First pass: precomputed contiguous K/V (copy outside the timed region) showed a
sharp cliff at 16512 tokens. Second pass: the copy is performed **inside** the
timed call, exactly as a production hook would do:

| q / kv length | L0 strided ms | L2 contiguous (copy inside) ms | reduction | K+V copy MB | output |
|---|---:|---:|---:|---:|---|
| 4096 / 4148 | 17.206 | 18.213 | −5.85% | 64.8 | bitwise equal |
| 6912 / 6964 | 43.405 | 44.886 | −3.41% | 108.8 | bitwise equal |
| 8160 / 8212 | 71.850 | 72.549 | −0.97% | 128.3 | bitwise equal |
| 12288 / 12340 | 130.586 | 137.974 | −5.66% | 192.8 | bitwise equal |
| **16512 / 16564** | **331.791** | **231.407** | **−30.26%** | 258.8 | **bitwise equal** |

The 16512-token case is a real backend layout cliff: compacting K/V before
SDPA removes 30% of the attention call even after paying the copy. The output
is `torch.equal` to the strided path (cosine 1.0, max|Δ| 0), so this is data
movement, not an approximation. At 12288 and below the copy costs more than it
saves, so the production threshold is **q_length >= 15000** (W7900 only).

Raw: `delivery/qir-kernel-2.0/evidence/LAYOUT_COPY_PROBE.json`,
`LAYOUT_SCOREBOARD.csv`, `ATTENTION_MICROBENCH.jsonl`.

## 4. End-to-end (2752x1536, 24 steps) — negative

Two clock windows were measured. In window A (baseline 276.626 s, exact GEMM
259.793 s) a research global hook suggested a layout-only 270.323 s and a
"combo" 254.624 s. In the fresh window C the **exact-GEMM-only** arm measured
254.672 s vs a fresh baseline 270.1 s (−5.71%), i.e. the same value as the
earlier "combo". The layout increment is therefore not distinguishable from
clock drift; the scoped adapter also produced zero hits in window C.

| arm | DiT s | step ms | window | note |
|---|---:|---:|---|---|
| baseline | 276.626 | 11444 | A | reference |
| exact GEMM | 259.793 | 10818 | A | −6.09% |
| layout only | 270.323 | 11262 | B | microbench-driven hook |
| exact GEMM + layout (global hook) | 254.624 | 10607 | A | not reproducible as incremental |
| **exact GEMM only (fresh)** | **254.672** | **10607** | **C** | **−5.71% vs fresh base 270.1** |

All arms are pixel-identical to the reference.

## 5. Decision: NO_ESTABLISHED_GAIN_IN_MODEL

The standalone 16512-token attention cliff is real and bitwise-safe (331.8 ->
231.4 ms, copy included), but the in-model end-to-end layer neither reproduced
a stable incremental gain nor passed a same-window single-variable A/B.
Verdict: `NO_ESTABLISHED_GAIN_IN_MODEL`.

* Not shipped as a product default.
* `configs/attention_layout.json` is a research negative.
* The product adapter does not import `attention_layout`.
* The standalone microbench is retained as a kernel-level observation for
  upstream discussion, not as an end-to-end claim.

## 6. What would be needed to revisit

* A same-window A/B with the scoped Qwen adapter actually hitting (hits > 0)
  and a ≥2% incremental step reduction with a paired CI.
* A profile of the layout arm showing the attention kernel time drops.
* RX 7900 XTX / product F0 re-qualification.
