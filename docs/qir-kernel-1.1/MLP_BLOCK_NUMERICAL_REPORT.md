# MLP Block Numerical Report

- Gate/Up and Down are bitwise identical to comfy-kitchen for the full 32-block
  DiT at 1024² and 2048² (fixed conditioning), including the SwiGLU down path.
- The independent integer reference (int64, sampled rows/cols) and full-tensor
  bitwise check pass for M=4096 and partial M=4148, N=4096/24576, K=4096/12288.
- No BF16 weight dequantization is performed; INT8 weight, INT32 accumulation,
  rowwise scales and BF16 epilogue are preserved.
- Kernel performance: Gate/Up 310.7→296.0 ms (−4.7%), Down 129.8→123.0 ms (−5.0%).
- End-to-end 8-step trace: 8/8 outputs SHA256 identical; pixels identical.
