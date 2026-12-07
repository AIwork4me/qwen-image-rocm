# F02 — VAE Performance Requalification (final code)

Source: PR #11 head `dfdb37d`; runtime ComfyUI `b5a4321`, PyTorch/ROCm frozen
in `ENVIRONMENT_LOCK_FINAL.json`. Same VAE weights and frozen latents as the
upstream mission. 10 warm-up + 30 timed synchronized-event decodes per arm and
resolution, plus an independent 10-timed process with reversed order.

| Resolution | Conv3D p50 | Conv2D p50 | Reduction | Speedup | Recheck Conv3D/Conv2D |
|---:|---:|---:|---:|---:|---:|
| 1024² | 901.7 ms | 503.2 ms | 44.20 % | 1.792× | 901.9 / 500.6 ms |
| 1536² | 1909.7 ms | 1187.1 ms | 37.84 % | 1.609× | 1908.7 / 1179.7 ms |
| 2048² | 3662.4 ms | 2412.6 ms | 34.12 % | 1.518× | 3662.8 / 2407.2 ms |

The 2048² result is 1.2 percentage points below the historical 35.32 %; the
base runtime is different (PR #11-final code, ComfyUI b5a4321, current MIOpen
cache state). The measured gain remains material. The 1024² result is better
than the historical 39.85 %. No historical number was substituted for a
current measurement.

Peak memory is unchanged within the VAE decode (same live working set;
Conv2D removes the vol2col workspace). All outputs are bitwise identical
(F01). Profiler confirms 680 `slow_conv_dilated3d` + 680 `vol2col` calls on the
baseline become 809 native `conv2d` calls on the research arm at 2048².

RCA of the 2048² gap: the baseline’s 3-D path is somewhat faster in the b5a4321
runtime than in the historical measurement, while the Conv2D path is similar;
the reduction ratio is therefore lower. No test condition was changed to chase
the historical number.
