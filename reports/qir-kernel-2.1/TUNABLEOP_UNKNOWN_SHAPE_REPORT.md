# TunableOp unknown-shape behaviour — physical evidence

Run: 1024×1024, 3 Euler steps, BF16, QIR21 exact table active,
`PYTORCH_TUNABLEOP_VERBOSE=3`, tuning disabled.

| Metric | Count |
|---|---:|
| `ResultEntry found` for `GemmTunableOp_BFloat16_TN` | 577 |
| `no result, using default` | 444 |

Qualified 4096-token shapes actually hit:

| key | hits |
|---|---:|
| `tn_4096_4096_4096_ld_4096_4096_4096` | 385 |
| `tn_24576_4096_4096_ld_4096_4096_24576` | 96 |
| `tn_4096_4096_12288_ld_12288_12288_4096` | 96 |

Unknown/prefix shapes observed (all stayed on stock `Default`):
`tn_24576_52_4096`, `tn_4096_52_12288`, `tn_4096_52_4096`,
`tn_24576_2_4096`, `tn_16384_2_4096`, `tn_4096_2_4096`, `tn_4096_1_4096`,
`tn_4096_2_256`, `tn_64_4096_4096`, `tn_4096_1152_4096` and the activation
self-test probe `tn_37_12345_37`.

No unknown shape was autotuned and no untuned row was recorded. Direct
microbench (4096³ table row vs 12345×37×37 unknown) was bitwise equal to the
stock reference for both. See `bench/results/qir-kernel-2.1/q21_faults` and
`raw/windows` evidence in the manifest.
