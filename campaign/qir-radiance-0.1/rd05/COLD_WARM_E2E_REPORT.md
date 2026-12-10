# Cold / warm E2E — what the prior baseline actually shows

The prior X01 runs used ComfyUI with `--cache-none`: every request re-ran every node, so the
`wall_s` values include model load and are **cold E2E**, not steady-state sampling. The one
`warm` run (1.30 s) was fully cached (`execution_cached` lists every node) and is not a sampling
measurement. There is no warm Radiance sample because Radiance never ran.

| tag | wall_s | interpretation |
|---|---:|---|
| bf16_1024_s24 | 61.08 | cold E2E |
| bf16_1024_s24_cold | 46.67 | cold E2E, second load |
| bf16_1024_s24_a | 58.94 | cold E2E |
| bf16_1024_s24_b | 60.31 | cold E2E |
| bf16_1024_s24_warm | 1.30 | all nodes cached; invalid as sampling time |
| bf16_2048_s40 | 355.47 | cold E2E |
| bf16_1920x1088_s40 | 135.43 | cold E2E |

Any comparison with the vendor's Radiance 10.5 s (model resident, 32 GB R9700) would be
cross-engine, cross-GPU and cross-load-state; it is not computed.
