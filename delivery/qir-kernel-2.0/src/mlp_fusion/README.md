# MLP fusion — NO_GO

This directory intentionally contains no kernel. Q06's mandatory entry gate was
not passed:

- Gate/Up is already a single GEMM in ComfyUI 0.43.0 Qwen-Image 2.1.
- The remaining SiLU*Up elementwise boundary is ~14.3 ms + 10.1 ms of a
  1559 ms 1024² step (<1.6%).
- A custom BF16 GEMM+SiLU epilogue would have to preserve the exact BF16
  rounding boundaries for a sub-1% ceiling.

Verdict: `NO_GO_LOW_ROI`. See `reports/qir-kernel-2.0/Q06_MLP_FUSION_VERDICT.md`.
