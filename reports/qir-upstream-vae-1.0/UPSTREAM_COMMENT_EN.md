**Independent W7900 validation for single-frame Conv3d-to-Conv2d specialization**

Thanks for the great work on this optimization. We independently investigated the same Qwen-Image 2.1 WanVAE bottleneck on AMD RDNA3 and qualified this PR on a physical W7900.

**Environment**
- AMD Radeon PRO W7900 Dual Slot 48 GB (Navi31 XTW-C, gfx1100, PCI 1002:744B, 96 CU, BDF 0000:23:00.0)
- ROCm 7.2.4 / amdgpu 7.1.3; PyTorch 2.10.0+rocm7.2.4 (HIP 7.2.53211)
- Tested exact head: `427eebc836cebac17903dd5d35642e1b87de88b5`
- ComfyUI base master: `237920dcce5b5c100e91789f9058c486ceeb60cc`
- Qwen-Image 2.1 WanVAE BF16; real frozen DiT latents; native `VAEDecode` path

**Performance (10 synchronized measurements per cell, two passes with reversed arm/latent order)**

| Resolution | Conv3D baseline | This PR | Latency reduction | Speedup |
|---|---:|---:|---:|---:|
| 1024² | 900.8 ms | 500.8 ms | 44.41 % | 1.799× |
| 2048² | 3388.1 ms | 2128.2 ms | 37.19 % | 1.592× |

A/B/C used the same PR-head source tree, dependencies, weights and frozen latent; A only removes the single-frame branch. At 2048² the profiler shows 680 `slow_conv_dilated3d` + 680 `vol2col` calls becoming zero, while `conv2d` goes from 129 to 809 (680 specialized + 129 native 2-D resamples). The trace shrinks from ~31 MB to ~1.1 MB.

**Numerical correctness**
The raw VAE output tensors are **bitwise identical** between the Conv3D baseline and this PR at both resolutions (`torch.equal`), not just identical uint8 pixels. RGBA pixel bytes are exact, PSNR = inf, SSIM = 1.0, alpha exact. Real-weight Conv3D-vs-Conv2D checks are also bitwise equal and agree with an FP64 CPU Conv3D reference within 0.235 % relative L2. No NaN/Inf.

**Engineering validation**
The native ComfyUI workflow `VAELoader → LoadLatent → VAEDecode → SaveImage` succeeded at 1024² and 2048² and produced pixels identical to the harness. T>1, a real temporal cache, non-zero temporal padding and non-zeros padding mode all correctly fall back to the original path.

**Additional finding**
The current guard does not check `input.device.type`, dtype or `QuantizedTensor`. On a ROCm build `torch.version.hip` is non-None even for CPU tensors, so the guard also fires for CPU T=1 calls. I reproduced this with a real CPU Conv3D (fast path taken; output still mathematically correct). A conservative guard that additionally requires CUDA device, 5-D input/weight, bf16, equal dtypes, empty args/kwargs and no `QuantizedTensor` keeps the same W7900 performance (500.2 ms / 2126.6 ms, within noise) and restores the CPU fallback. This is a behavioral boundary issue, not a reproduced wrong image, so I do not consider it merge-blocking for the Wan BF16 GPU path. The conservative patch is provided as a reference in case you want to tighten that boundary.

**Reproducible evidence**
- Research PR: https://github.com/AIwork4me/qwen-image-rocm/pull/12
- Physical validation: https://github.com/AIwork4me/qwen-image-rocm/blob/ac255b150a134c34ac78add46eb9021d5e1d37d4/reports/qir-upstream-vae-1.0/W7900_PHYSICAL_VALIDATION.md
- Correctness report: https://github.com/AIwork4me/qwen-image-rocm/blob/ac255b150a134c34ac78add46eb9021d5e1d37d4/reports/qir-upstream-vae-1.0/CORRECTNESS_REPORT.md
- Reconciliation: https://github.com/AIwork4me/qwen-image-rocm/blob/ac255b150a134c34ac78add46eb9021d5e1d37d4/reports/qir-upstream-vae-1.0/UPSTREAM_RECONCILIATION.md
- Raw timings/scoreboards: https://github.com/AIwork4me/qwen-image-rocm/tree/ac255b150a134c34ac78add46eb9021d5e1d37d4/bench/results/qir-upstream-vae-1.0
- Minimal guard patch: https://github.com/AIwork4me/qwen-image-rocm/blob/ac255b150a134c34ac78add46eb9021d5e1d37d4/patches/upstream-vae-1.0/safe_single_frame_conv2d.patch
- Reproduction scripts and tests: https://github.com/AIwork4me/qwen-image-rocm/tree/ac255b150a134c34ac78add46eb9021d5e1d37d4/bench/qir_upstream_vae

These results are W7900-only and do not claim validation on other GPUs, FP16, FP32 or quantized VAE paths. Happy to collaborate on any remaining regression coverage.
