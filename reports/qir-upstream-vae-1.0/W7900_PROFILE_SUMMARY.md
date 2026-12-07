# W7900 Profiler Summary (one 2048² decode, profiler excluded from timing)

Command shape: `run_vae_arm.py --profile --latent 2048:qsafe11_s42_2048.pt`.

| Op | A count | A self CUDA (ms) | B count | B self CUDA (ms) | C count | C self CUDA (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `aten::slow_conv_dilated3d` | 680 | 1315.1 | 0 | 0 | 0 | 0 |
| `vol2col_kernel<BFloat16>` | 680 | 468.8 | 0 | 0 | 0 | 0 |
| `aten::_slow_conv2d_forward` | 129 | 416.8 | 809 | 1622.3 | 809 | 1622.3 |
| `im2col_kernel<BFloat16>` | 127 | 93.0 | 681 | 441.9 | 681 | 441.9 |
| `aten::conv3d` (CPU dispatch) | 680 | 0 | 0 | 0 | 0 | 0 |
| `aten::conv2d` (CPU dispatch) | 129 | 0 | 809 | 0 | 809 | 0 |

Interpretation: B/C replace the 680 decomposed 5-D convolutions
(`vol2col + GEMM + col2im`, surfaced as `slow_conv_dilated3d`) with MIOpen 2-D
convolutions. The remaining 129 Conv2D calls are the VAE's own 2-D resample
convolutions and are unchanged. The profiler confirms the mechanism behind the
measured latency drop; it is not used as a timing result.

Raw data: `bench/results/qir-upstream-vae-1.0/prof_A_2048.json`,
`prof_B_2048.json`, `prof_C_2048.json`. Traces B/C are small and retained;
the 31 MB A trace is retained as an external artifact with SHA-256 in
`ARTIFACT_MANIFEST.json`.
