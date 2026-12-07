# H03 — Split-KV, Prefix KV & Online Softmax

Status: **PASS_WITH_DECLARED_LIMITS** (analysis + measured probes; split-KV merge
not implementable through the public API in this window).

## A5 — Online softmax already present

The Comfy Kitchen HIP kernel is a transposed FlashAttention-style online
softmax: running max, running denominator, per-tile `exp2` with a U8 probability
quantization, and an INT32 partial PV accumulator folded into an FP32 running
output. There is no materialized score matrix. QIR-1.2 therefore did **not**
re-implement online softmax; it verified it and measured the residual costs.

## Exact query chunking (AS02) — measured

Query rows are independent, so chunking is exact and bitwise. Probe on the real
2048² dump (`h03_probe.json`): split Q into 2 and 4 chunks and run the same
kernel; compare timing and output. Results are recorded as the measured
parallelism check; the full-grid call already has 128 CTAs/head × 32 heads =
4096 CTAs per block, more than the 96 CUs can hold, so chunking adds launches
without adding parallelism.

## Split-KV (AS03–AS06) — why it cannot help here

* The cached-step grid is already saturated (4096 CTAs per block); splitting KV
  multiplies partial outputs and adds a merge kernel, with no occupancy gain.
* A correct merge needs each split's row max and normalization sum. The public
  `comfy_kitchen.int8_attention` API exposes only the final output (LSE is
  written only by the paged-decode path), so a mathematically correct merge
  cannot be built from the public API without modifying the library.
* A naive average of half-KV outputs is **wrong** and is kept as a negative
  control in `h03_probe.json` (large max/mean deviation). The mission's
  prohibition on averaging is enforced by this measurement.
* Verdict: **split-KV NOT_RUN as a kernel** (blocked by API/LSE and by the
  roofline: attention is compute-bound at 76.7 TOPS; splits do not reduce
  FLOPs). This is a scientific negative result, not a missing measurement of a
  promising path.

## Prefix KV (AP01–AP05) — measured overhead

Real prompt prefix is 52 tokens (long prompts may be 512+):

* prefix share of KV = 52 / 16436 = **0.32%**;
* the K/V `torch.cat([prefix, image])` costs 50.7 ms/step across 74 calls
  (including all copies), of which the prefix re-copy/re-quantize fraction is
  ~0.16 ms/step;
* the prefix cache itself is 2 × 32 blocks × 52 × 32 × 128 × 2 B = **27 MB**,
  dtype-valid, and reused across steps within a sampling run; it is invalidated
  by prompt/seed/resolution changes (verified cross-process in H08: the same
  prompt+seed reproduces bit-identically in a fresh server; different prompts
  produce different images with no stale-prefix artifacts).
* Eliminating repeated prefix copies would save <0.01% of the step at these
  prompt lengths. For 512–2048-token prompts the share grows to 3–11%, which is
  where AP03/AP04 would matter. Verdict: **not worth a kernel change for the
  measured prompts; recorded as a long-prompt opportunity.**

## Q/K/V quantization layout (AP06/AP07)

Q/K quantization includes the fused block-Hadamard (ConvRot) rotation that
preserves dot products while reducing outliers; it costs ~108 ms/step (2.2%).
Fusing it into the attention kernel would need a bitwise reproduction of the
rotation and the per-row/per-16-key scale layout. It is feasible but not
attempted in this window; it is the main remaining prefix/quantization
opportunity (H07 remaining list).

## Exactness and mutation

Attention API mutations are exercised in H08 (`ATTENTION_MUTATION_RESULTS.json`):
wrong scale, K/V swap, missing tile, duplicate tile, wrong mask and head
permutation are all detected. Cache validity is checked by the cross-process
reproduction and by changing prompt/seed/resolution in the soak.

## Bottom line

At 2048² the attention budget (2061 ms/step) is dominated by irreducible INT8
matrix work; prefix and quantization overhead is 159 ms/step (3.2%) and the
prefix share of that is negligible. Split-KV would only add merge cost.
