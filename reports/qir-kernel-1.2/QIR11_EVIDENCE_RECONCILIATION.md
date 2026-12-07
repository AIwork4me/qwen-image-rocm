# QIR-1.1 Evidence Reconciliation & Errata (QIR-KERNEL-1.2 / H00)

Status: **written at H00, before any H01+ candidate result was observed.**
Historical files are not overwritten; every correction below is an Erratum or a
new QIR-1.2 record.

Repository state at mission start (verified against GitHub):

| item | value |
|---|---|
| origin main | `acc318fc593c1be331f81de1a03a9ce15cffd314` |
| PR #10 | **OPEN, not merged**; head `34172c8cef00b5b6b9f0d301d988fe8818341893`, base = PR #9 branch; mergeable_state `unstable` |
| PR #9 | OPEN, head `b0966855abb1d8d73fe381d548dadc2ad70fff2e` |
| PR #8 | OPEN, head `538aca6eaaa0a6b3b734ea93948fdf1e58c35203` |
| QIR-1.2 branch | `mission/qir-kernel-1.2-attention-vae-scientific-closure`, branched from PR #10 head (stacked draft) |

## E1 — Soak units are mislabeled (ERATUM)

`campaign/SOAK_SUMMARY.json` in QIR-1.1 stores
`cached_step_1024_ms: {median: 0.874, p95: 0.875, ...}`. 0.874 **milliseconds**
is physically impossible for a 1024² DiT step; the source field is seconds.
Correct reading: 874 ms (0.874 s), which agrees with the fresh baseline
(874.0 ms median). The historical file is left untouched; QIR-1.2 uses explicit
`_ms`/`_s` suffixed fields only.

## E2 — The 2048² soak ran the tiled-VAE profile, not the untiled profile (ERATUM)

The same soak summary states `dit_2048_s.median = 40.194`,
`vae_2048_s.median = 14.5455`, `vram_peak_2048_mb = 13465.2`. Those values are
only consistent with **tiled VAE 1024** (historical table: 13.26 GB,
14.9 s), not with the untiled 2048² headline (27.19 GB, 3.417 s).
Consequences:

* the 2048 soap "0 failures / VRAM peak 13.47 GB" cannot be inherited as an
  untiled-profile stability result;
* the mission's new 22 GiB candidate must run its own 2048² continuous
  generation soak (done in H09).

## E3 — NOT_RUN rows carry unrelated combination scores (ERATUM, attribution)

36 rows of `bench/results/SEVEN_GROUP_EXPERIMENT_MATRIX.csv` are `NOT_RUN` yet
their DiT/E2E columns quote scores from *different* experiments:

| group | rows | quoted score | actual source experiment |
|---|---|---|---|
| G2 (hipBLASLt/TensileLite/stack/version) | B04, B05, B08, B09 | `BF16 40-step 63.66→53.68 (Tier R)` | BF16 TunableOp run, not the named hypothesis |
| G3 (quantization kernels) | Q03, Q04, Q06, Q07, Q09 | `A0 7.400/A1 7.2935/A2 7.050` | Fused-QKV/XOR GEMM ablation |
| G1 staged register commit | G15 | `1024 -3.2%; +fusedQKV -4.73%` | XOR / Fused-QKV experiments |

This is exactly the mis-attribution the mission forbids. QIR-1.2's
`REMAINING_EXPERIMENT_RECONCILIATION.csv` re-lists these rows with the score
columns cleared and an explicit `NOT_RUN` status.

## E4 — Non-standard JSON in the final verdict (ERATUM)

`reports/qir-kernel-1.1/FINAL_VERDICT.json` contains
`"max_diff_vs_baseline": NaN` (`mut_skip_partial_tile`). `NaN` is not valid
standard JSON. QIR-1.2 emits only RFC-8259 JSON (`null` plus an explicit status
for unavailable/unstable measurements).

## E5 — The "87.59" figure is AdaLN milliseconds, not TOPS (ERATUM, units)

`profiles/int8_2048_base/key_averages.json` shows
`adaln_kernel ... self_cuda_ms = 87.59, count = 65`. The QIR-1.1 discussion
juxtaposes 86 / 87.59 / 90.3 as if they were the same quantity. They are not:

| number | meaning | evidence |
|---:|---|---|
| 86.0 TOPS | measured baseline INT8 GEMM, real Qwen-Image shapes | `GEMM_TILE_SCOREBOARD.csv` |
| 90.3 TOPS | measured XOR GEMM, real `gate_up` shape | `sweep_gemm.json` |
| 94.2 TOPS | synthetic LDS-fed WMMA issue probe | `mma_peak.json` |
| 100.1 TOPS | synthetic pure-issue WMMA probe | `mma_peak2.json` |
| 87.59 **ms** | AdaLN kernel time in one 2048² step | profile above |

No QIR-1.2 claim mixes these denominators.

## E6 — Tiled-VAE "cost" arithmetic is not self-consistent (ERATUM)

`FINAL_MEMORY_SCOREBOARD.csv` lists cost_s = 8.1 / 10.9 / 21.3 for tiles
1536 / 1024 / 512, but the QIR-1.1 text's own VAE times are 12.3 / 14.9 / 25.6 s
against 3.4 s untiled. The implied deltas are ~8.9 / 11.5 / 22.2 s, i.e. one
second-class discrepancy that cannot be resolved from the historical files.
QIR-1.2 therefore re-measures **VAE-only** decode without the DiT resident
(Contract V) and reports absolute decode time and exact peak bytes, not
differences of differently-timed runs.

## E7 — Contract B in QIR-1.1 excluded real pipeline overhead (ERATUM, definition)

`gpu_pipeline_latency.optimized_s = 7.965` equals `ksampler_s + vae_decode_s`
exactly (7.054 + 0.911). The client-observed wall of the same runs is
8.22–8.53 s. Conditioning transfer, image conversion, PNG encode and history
fetch are outside the historical number. QIR-1.2 Contract B reports three
separate quantities: compute sum, server pipeline wall (conditioning-ready →
PNG bytes) and client-observed wall.

## E8 — Attention "128-key tile" must not be inferred from CUDA (source audit)

The 2048² cached-step attention numbers in QIR-1.1
(31 × INT8 attention = 1782.33 ms, block-0 AOTriton = 222.60 ms, Q=16384,
K/V=16436, 32 heads × 128) are reproducible and the profile is indeed a
**cached** step (call index 2 = third DiT forward). The launched kernel is
`int8_attn_kernel<128, 64, MaskMode::kNone, bf16>` — **CTA_K = 64**.
comfy-kitchen source comment (0.2.40 and 0.2.42 are attention-identical):

> Always 64. … the wide tile is implemented here too and measures slower on
> RDNA, where V is staged transposed and the tile doubles both LDS allocations
> at once.

The CUDA backend's 128-key tile is therefore not the RDNA schedule, and the
QIR-1.1 prose that treats the 128-key path as active on gfx1100 is corrected.

## E9 — Fresh baseline reproduces QIR-1.1 within noise (CONFIRMED)

| profile | 1024² cached | 1024² DiT 8-step | 1024² VAE | 2048² cached | 2048² DiT 8-step | 2048² VAE | 2048² peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| QIR-1.1 reported | 874 ms | 7.054 s | 0.912 s | 5008–5009 ms | 40.198 s | 3.417 s | 27.19 GB |
| H00 fresh (QIR-SAFE 1.1, 3 seeds) | **874.0 ms** | **7.054 s** | **0.912 s** | **5008.0 ms** | **40.193 s** | **3.417 s** | **26.69 GB** |
| H00 original INT8 (no QIR kernel) | 918.0 ms | 7.401 s | 0.911 s | 5158.0 ms | 41.377 s | 3.416 s | 27.19 GB |

Images are pixel-byte identical between base and safe at every seed at both
resolutions (1024²: 3/3; 2048²: 3/3). The 0.5 GB peak difference at 2048² is
allocator/fragmentation state, not a semantic difference; QIR-1.2 re-measures
exact bytes for every memory claim.

## E10 — Scope of QIR-1.1 numerical proofs (CLARIFIED)

* Tier S is relative to the frozen QIR-SAFE 1.1 baseline, not to a
  mathematical-reference SDPA. The INT8 attention itself is a quantized,
  approximate operator; QIR-1.2 adds an independent chunked-FP32 reference to
  quantify that absolute error separately (H02).
* BF16 TunableOp remains **Tier R** under the inherited latent gate; no QIR-1.2
  result retroactively changes it.
* Contract C remains **NOT_ESTABLISHED** (no OpenVINO runtime: `import
  openvino` fails; the PyTorch CPU TE is not used as E2E evidence).
