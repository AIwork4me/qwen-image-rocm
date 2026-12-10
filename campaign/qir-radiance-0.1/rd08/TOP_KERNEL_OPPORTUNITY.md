# Top kernel opportunity — and why it is not the next step

## Measured
`gemm_nt_q_i8a8` reaches **43.7–61.3 TOPS** on 1024² DiT shapes and **49.8–57.0 TOPS** on 2048²
shapes on the RX 7900 XTX. The prior same-GPU BF16 stock GEMM is ~94.7 TFLOPS. The INT8 kernel is
memory/reuse-limited (weight read once per 128-row block, activation once per 128-column block),
not WMMA-throughput-limited.

## Candidate optimization
A larger N tile or a persistent weight tile would raise arithmetic intensity and could plausibly
move the kernel toward 90–120 TOPS. That is a bounded, high-ROI kernel project **only if** the
model can run on gfx1100 at all.

## Why it is not this round's work
The Qwen-Image graph has no native gfx1100 image path: 17 generator ops have no libr3d row and
would be placed on libavx (CPU). Optimising the i8a8 GEMM would produce a faster kernel for a model
whose attention and VAE still run on the host. The correct order
is: port the image-generation op set (or move to gfx1201), then profile the engine, then tune the
GEMM. No libr3d code was changed in this campaign.
