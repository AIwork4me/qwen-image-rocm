# H02 — INT8 Attention Kernel Autotuning (Blocks 1–31)

Status: **PASS_WITH_DECLARED_LIMITS**. One bitwise schedule win (+1.07% kernel),
five measured negatives, stage targets not reached (roofline-bound).

## Setup

* Real tensors dumped from a production 2048² cached step (block 10, step 1):
  Q `[1,32,16384,128]`, K/V `[1,32,16436,128]`, no mask
  (`traces/attn_2048_safe/attn_dump_s1_b10.pt`).
* Harness: `bench/qir_kernel_lab/attn12_bench.py` — 10 warmup / 30 timed
  iterations, CUDA events, median/p95/CV, 50-rep repeat-stability, bitwise vs
  the stock kernel output on every head, sampled FP32 reference.
* Baseline: comfy-kitchen 0.2.40 installed wheel. Source parity control:
  0.2.42 stock build (bitwise identical, 57.43 ms vs 57.40 ms).

## Results (2048², one block, kernel-only)

| ID | candidate | median ms | p95 | TOPS | bitwise vs stock | verdict |
|---|---|---:|---:|---:|---|---|
| AT01 | stock (CTA_Q=128, CTA_K=64, LDS pad 16) | 57.397 | 57.489 | 76.87 | reference | control |
| AT00 | upstream source 0.2.42 stock | 57.429 | 57.617 | 76.83 | **yes** | source parity confirmed |
| AT16a | **CTA_Q=64** | **56.788** | **56.902** | **77.69** | **yes** | **WINNER (−1.07%)** |
| AT02 | CTA_Q=256 | 64.523 | 64.645 | 68.38 | yes | negative (+12.4%) |
| AT16b | CTA_Q=32 | 83.638 | 98.359 (CV 7%) | 52.75 | yes | negative (+45.7%) |
| AT06 | LDS pad 8 (gfx11) | 154.057 | 154.195 | 28.64 | yes | negative (2.7×) |
| AT03 | CTA_K=128 with CTA_Q=64 | 69.329 | 69.585 | 63.64 | **no** (max abs 0.0625) | negative (Tier N at best) |

Mechanism: 4 waves/CTA (128 threads) with the same 19 KB LDS and register
footprint doubles the number of resident CTAs versus 8 waves, improving latency
hiding; K/V traffic per query is unchanged. CTA_Q=256 halves K/V reloads but
loses occupancy; CTA_Q=32 has too little work per CTA. The 16-byte LDS pad is
essential (bank conflicts at 8). The 128-key tile changes the online-softmax
reduction order (not bitwise) and is slower — matching the upstream RDNA note.

## Full-transformer evidence

Profiled full cached step (all 31 blocks):

| arm | INT8 attention device time | step |
|---|---:|---:|
| stock 0.2.42 | 1781.0 ms | 5.006 s |
| CTA_Q=64 | **1764.4 ms (−0.93%)** | 5.05 s* |

\*The wall-clock step difference is dominated by a run-position/thermal bias of
±30–40 ms that flips sign with arm order (measured in AB and BA runs). The
kernel-level saving is established; the **full-step wall effect is
NOT_ESTABLISHED** at 0.3% scale, and this candidate alone does not meet the 2%
DiT gate.

## Integration

The winner is delivered as a one-line source patch
(`patches/qir-kernel-1.2/attention_ctaq64.patch`) and can be injected into the
stock package without swapping comfy-kitchen: `QIR12_ATTN_LIB=<lib>` routes the
unmasked launch through a ctypes bridge to a separately built extension
(validated bitwise against the installed wheel; `libqir_attn_ck64.so`
sha256 `2af95e0c…fa81`). Masked/prefixed calls stay on the installed backend.

## Negative-result value

The eight schedule axes most likely to matter (Q tile 32/64/128/256, K tile
64/128, LDS padding 8/16, per-CTA occupancy) are now measured on the real 2048²
shape. The kernel is at 76.6% of the pure-issue ceiling and 85% of the
real-shape GEMM rate; the remaining headroom is small. The stage target
(≤1500 ms) and stretch (≤1000 ms) are not reachable without changing the math
(see `ATTENTION_ROOFLINE.json`).
