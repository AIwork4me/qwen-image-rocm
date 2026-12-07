# Independent Recompute (QIR-1.2)

Rebuilt from raw runner records/JSON, not from scoreboards.

## Fresh baseline (recomputed)

```
{
 "i8_1024/base": {
  "cached_ms": 918.0,
  "dit_s": 7.401,
  "vae_s": 0.911,
  "wall_s": 8.528,
  "peak_mb": 13593.4,
  "n": 3
 },
 "i8_1024/safe": {
  "cached_ms": 874.0,
  "dit_s": 7.054,
  "vae_s": 0.912,
  "wall_s": 8.235,
  "peak_mb": 13539.4,
  "n": 3
 },
 "i8_2048/base": {
  "cached_ms": 5158.0,
  "dit_s": 41.377,
  "vae_s": 3.416,
  "wall_s": 45.66,
  "peak_mb": 27193.0,
  "n": 3
 },
 "i8_2048/safe": {
  "cached_ms": 5008.0,
  "dit_s": 40.193,
  "vae_s": 3.417,
  "wall_s": 44.633,
  "peak_mb": 26685.6,
  "n": 3
 }
}
```

## Attention standalone (recomputed medians/p95)

```
[
 {
  "label": "ck64_via_lib",
  "median_ms": 56.7848,
  "p95": 56.9378,
  "tops": 77.697,
  "bitwise": true
 },
 {
  "label": "stock_02040",
  "median_ms": 57.3967,
  "p95": 57.4892,
  "tops": 76.869,
  "bitwise": null
 },
 {
  "label": "stock_02042",
  "median_ms": 57.4291,
  "p95": 57.6166,
  "tops": 76.825,
  "bitwise": true
 },
 {
  "label": "v1_ctaq256",
  "median_ms": 64.523,
  "p95": 64.6453,
  "tops": 68.379,
  "bitwise": true
 },
 {
  "label": "v2_ctaq64",
  "median_ms": 56.7877,
  "p95": 56.9019,
  "tops": 77.693,
  "bitwise": true
 },
 {
  "label": "v3_ctaq32",
  "median_ms": 83.6381,
  "p95": 98.3586,
  "tops": 52.751,
  "bitwise": true
 },
 {
  "label": "v4_ctaq64_pad8",
  "median_ms": 154.0567,
  "p95": 154.1951,
  "tops": 28.639,
  "bitwise": true
 },
 {
  "label": "v5_ctaq64_k128",
  "median_ms": 154.0242,
  "p95": 154.1819,
  "tops": 28.645,
  "bitwise": true
 },
 {
  "label": "v5b_ctaq64_k128",
  "median_ms": 69.3294,
  "p95": 69.5854,
  "tops": 63.638,
  "bitwise": false
 }
]
```

## VAE decodes (raw node records)

```
[
 {
  "tag": "pareto",
  "file": "vae_t1024_1796624182.json",
  "gpu_ms": 13415.085,
  "peak_mb": 5452.6,
  "alloc_mb": 3572.2
 },
 {
  "tag": "pareto",
  "file": "vae_t1536_1796624167.json",
  "gpu_ms": 11328.52,
  "peak_mb": 10150.6,
  "alloc_mb": 7183.7
 },
 {
  "tag": "pareto",
  "file": "vae_t512_1796624211.json",
  "gpu_ms": 26021.914,
  "peak_mb": 2836.6,
  "alloc_mb": 1405.8
 },
 {
  "tag": "pareto",
  "file": "vae_untiled1024_1796624214.json",
  "gpu_ms": 999.137,
  "peak_mb": 5148.6,
  "alloc_mb": 3572.2
 },
 {
  "tag": "pareto",
  "file": "vae_untiled2048_1796624153.json",
  "gpu_ms": 3895.555,
  "peak_mb": 16401.6,
  "alloc_mb": 12239.5
 },
 {
  "tag": "conv2d_fast",
  "file": "vae_conv2d_fast_r0_1796624391.json",
  "gpu_ms": 2477.709,
  "peak_mb": 18954.0,
  "alloc_mb": 13780.3
 },
 {
  "tag": "conv2d_fast",
  "file": "vae_conv2d_fast_r1_1796624439.json",
  "gpu_ms": 2244.976,
  "peak_mb": 18956.7,
  "alloc_mb": 13780.3
 },
 {
  "tag": "conv2d_fast",
  "file": "vae_conv2d_fast_r2_1796624443.json",
  "gpu_ms": 2210.031,
  "peak_mb": 18956.7,
  "alloc_mb": 13780.3
 },
 {
  "tag": "mem16_final",
  "file": "vae_mem16_final_r0_1796624544.json",
  "gpu_ms": 2469.582,
  "peak_mb": 16243.4,
  "alloc_mb": 12239.5
 },
 {
  "tag": "mem16_final",
  "file": "vae_mem16_final_r1_1796624593.json",
  "gpu_ms": 2215.193,
  "peak_mb": 16248.4,
  "alloc_mb": 12239.5
 },
 {
  "tag": "mem16_final",
  "file": "vae_mem16_final_r2_1796624598.json",
  "gpu_ms": 2187.999,
  "peak_mb": 16248.6,
  "alloc_mb": 12239.5
 },
 {
  "tag": "fp16vae2048",
  "file": "vae_fp16vae2048_r0_1796623725.json",
  "gpu_ms": 3808.327,
  "peak_mb": 18948.6,
  "alloc_mb": 12239.5
 },
 {
  "tag": "fp16vae2048",
  "file": "vae_fp16vae2048_r1_1796623731.json",
  "gpu_ms": 3388.532,
  "peak_mb": 18948.9,
  "alloc_mb": 12239.5
 }
]
```

## Soak (recomputed per shape)

```
{
 "1024x1024": {
  "n": 21,
  "wall_med_s": 10.99,
  "peak_max_mb": 9487.9,
  "vae_ms_med": 548.9
 },
 "2048x2048": {
  "n": 5,
  "wall_med_s": 45.9,
  "peak_max_mb": 17796.0,
  "vae_ms_med": 2184.1
 },
 "768x768": {
  "n": 1,
  "wall_med_s": 6.9,
  "peak_max_mb": 8523.3,
  "vae_ms_med": 332.1
 },
 "1024x768": {
  "n": 1,
  "wall_med_s": 8.52,
  "peak_max_mb": 8617.2,
  "vae_ms_med": 423.1
 },
 "1536x1536": {
  "n": 1,
  "wall_med_s": 22.91,
  "peak_max_mb": 11872.2,
  "vae_ms_med": 1223.6
 },
 "2048x1536": {
  "n": 1,
  "wall_med_s": 31.98,
  "peak_max_mb": 14032.0,
  "vae_ms_med": 1636.8
 }
}
```

Failures: 0 / 30 images.
