# Q07 — Exact KV Cache & Residency Verdict

**Verdict: `NO_GO_NO_BOTTLENECK` for KV cache re-engineering; residency work
not admitted.**

## 1. Source audit

ComfyUI 0.43.0 `comfy/ldm/qwen_image21/model.py` already implements:

* `block_causal_attention`: fills a prefix KV cache at step 0 with the native
  mask, then runs target queries over `[prefix, target]`.
* `prefix_cached_attention`: cached steps concatenate the exact prefix K/V with
  the new target K/V and run full attention; no approximation.
* `prefix_cache_key`: includes context shape, reference count, target shape,
  slots, and reference shapes, so prompt/reference/shape changes invalidate the
  cache.

This is the exact native cache required by the frozen contract. The
optimization would be a rewrite, not a missing feature.

## 2. Measured cost

In the 1024² BF16 cached step the KV concatenation appears as `aten::cat`
(74 calls in the INT8 profile; ~9.2 ms per step in the BF16 profile), <1% of
the 1.56 s step. At high resolution the attention compute dominates; the cat is
still a small fraction. There is no evidence of a cache-related bottleneck
that could cover the engineering cost of a custom cache.

## 3. Memory/residency observations

* 1024² sampled peak: ~20.3 GB; 1536×1152: ~22.7 GB; 2752×1536: ~33.5 GB.
* The 2752×1536 peak already exceeds a 24GB RX 7900 XTX; a 24GB strategy is a
  separate qualification task, not a kernel tweak.
* No weight re-transfer or H2D/D2H copy was observed in the timed GPU path
  (frozen conditioning; model resident).

## 4. Decision

`NO_GO_NO_BOTTLENECK`: keep the native exact cache. No cache mutation, no
stale-prefix reuse experiment, and no residency patch is shipped. The 24GB
memory strategy remains `TARGET_HARDWARE_PENDING`.

Required mutation tests (stale cache, wrong prefix identity, wrong length,
token ordering) are therefore **not applicable to a delivered optimization**;
the native ComfyUI cache-key logic remains untouched.
