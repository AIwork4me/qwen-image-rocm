# QIR-UPSTREAM-VAE-1.0 — Executive Summary

**Question:** does the single-frame Conv3d→Conv2d specialization in ComfyUI
PR #17906 reproduce on a physical AMD Radeon PRO W7900 (gfx1100), and is the
stricter BF16 guard from #16524 still needed?

**Tested artifact:** exact PR #17906 head
`427eebc836cebac17903dd5d35642e1b87de88b5`, based on master
`237920dcce5b5c100e91789f9058c486ceeb60cc`. The local tree was reconstructed
from the GitHub tree and all 1,380 blob hashes were verified.

**Environment:** AMD Radeon PRO W7900 Dual Slot 48 GB, PCI `1002:744B`,
subsystem `1002:0E0C`, 96 CUs, gfx1100, BDF `0000:23:00.0`; ROCm 7.2.4 /
amdgpu 7.1.3; PyTorch 2.10.0+rocm7.2.4, HIP 7.2.53211; BF16 WanVAE
`qwen_image_2.1_vae_bf16.safetensors` (SHA-256 `bb21f747…76b7c9`).

## Results

| Resolution | A: Conv3D | B: #17906 | C: safe guard | Reduction (B / C) | Speedup |
|---|---:|---:|---:|---:|---:|
| 1024² | 900.8 ms | 500.8 ms | 500.2 ms | 44.41 % / 44.47 % | 1.799× / 1.801× |
| 2048² | 3388.1 ms | 2128.2 ms | 2126.6 ms | 37.19 % / 37.23 % | 1.592× / 1.593× |

Ten synchronized measurements per arm/cell, two passes with reversed arm and
latent order; first decode, one warm-up, raw timings retained. B and C are
within noise of each other (`NO_ESTABLISHED_DIFFERENCE`).

* Profiler at 2048²: A has 680 `slow_conv_dilated3d` + 680 `vol2col`; B/C have
  zero and 809 `conv2d` calls (680 specialized + 129 native 2-D resample).
* Native ComfyUI `VAELoader → LoadLatent → VAEDecode → SaveImage` workflows were
  run from the B and C sources at both resolutions. Decoded RGBA pixels are
  byte-identical to the harness outputs.
* Raw VAE output is **bitwise identical** between A, B and C at 1024² and
  2048² (`torch.equal`, PSNR ∞, SSIM 1.0, alpha exact). Real-weight operator
  checks against FP64 CPU Conv3D also pass.

## Engineering finding

B's guard omits `input.device.type == "cuda"`, dtype and `QuantizedTensor`
checks. Because `torch.version.hip` is non-None on a ROCm build even for CPU
tensors, B takes the Conv2D branch for CPU T=1 calls. C falls back to the
original Conv3D. This is a behavioral contract violation, not a reproduced
wrong image; B remains numerically qualified for the Wan BF16 GPU path. C also
limits the validated fast path to BF16, as required by this mission.

## Recommendation

B and C both pass the performance and numerical gates. #17906 can proceed.
C is a zero-cost conservative reference; adopting its device/dtype/quantized
checks would remove the CPU path change. No duplicate ComfyUI PR was created.

**Limitations:** only W7900 gfx1100, Qwen-Image 2.1 WanVAE BF16, 1024²/2048²,
single-frame frozen latents were tested. Windows, RDNA2/RDNA4, NVIDIA, FP16,
FP32, quantized VAEs and multi-frame video were not validated.
