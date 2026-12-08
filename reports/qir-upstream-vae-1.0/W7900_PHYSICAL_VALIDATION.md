# U03 — W7900 Physical A/B/C Validation

## 1. Isolation design

All three arms use the **same reconstructed PR #17906 head tree**
(`427eebc836cebac17903dd5d35642e1b87de88b5`, base master `237920dc`) and the same
PyTorch, ROCm, VAE weights, frozen latent, inference mode and benchmark script.

| Arm | Source difference |
|---|---|
| A — Conv3D baseline | the three-line single-frame branch is removed; everything else identical |
| B — upstream candidate | unmodified PR #17906 head |
| C — safe candidate | B with the conservative BF16/GPU/ndim/dtype/QuantizedTensor guard |

Only the guarded branch differs. The MiniMax VAE and `_fp16_linear_wanted`
changes present in the PR are identical in A/B/C and are not claimed as part of
the measured gain.

Execution order was `A,B,C` for pass 1 and `C,B,A` for pass 2. Each process used
a fresh VAE load, one recorded first decode, one warm-up, and five timed decodes
per frozen latent. Latent order was 1024→2048 in pass 1 and 2048→1024 in pass 2.
`torch.inference_mode()` matches the native ComfyUI execution wrapper. Timings
use synchronized `torch.cuda.Event`; profiler runs are excluded from timings.

## 2. Performance result (10 paired measurements per cell)

| Res | Arm | p50 (ms) | min (ms) | max (ms) | first decode p50 (ms) | Reduction vs A | Speedup |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1024² | A | 900.8 | 899.3 | 903.0 | 1402.7 | — | 1.000× |
| 1024² | B | 500.8 | 497.4 | 503.1 | 1002.9 | **44.41 %** | **1.799×** |
| 1024² | C | 500.2 | 498.5 | 502.7 | 1009.1 | **44.47 %** | **1.801×** |
| 2048² | A | 3388.1 | 3377.4 | 3397.7 | 3394.4 | — | 1.000× |
| 2048² | B | 2128.2 | 2115.2 | 2137.5 | 2120.7 | **37.19 %** | **1.592×** |
| 2048² | C | 2126.6 | 2118.1 | 2137.7 | 2124.1 | **37.23 %** | **1.593×** |

`Latency reduction = (A − Candidate) / A`; `Speedup = A / Candidate`.
All 60 individual measurements are in `W7900_RAW_TIMINGS.jsonl` (two passes ×
five iterations × three arms × two latents). No slow sample was removed.

The B↔C difference is 0.12 % at 1024² and 0.08 % at 2048², below run-to-run
spread. The verdict for the safety guard's runtime cost is
**NO_ESTABLISHED_DIFFERENCE**.

The historical 39.85 %/35.32 % reference was not reused; the measured current
reduction is 44.4 %/37.2 %.

## 3. Memory

Pass-1 per-decode peaks (BDF-bound sysfs sampling at 20 ms + torch allocator):

| Res | Arm | peak allocated | peak reserved | sampled device peak |
|---:|---|---:|---:|---:|
| 1024² | A / B / C | 3.74 GB | 4.18 GB | 4.11 GB |
| 2048² | A / B / C | 12.83 GB | 14.55 GB | 13.22 GB |

No arm OOMed and no tiled fallback was triggered. The sysfs counter is sampled,
so it is reported as an observed peak, not a hardware capacity guarantee.

## 4. Dispatch and profiler evidence (2048²)

`torch.profiler` on one full decode, formal timing excluded:

| Kernel/PyTorch op | A | B | C |
|---|---:|---:|---:|
| `aten::slow_conv_dilated3d` | 680 | 0 | 0 |
| `vol2col_kernel<BFloat16>` | 680 | 0 | 0 |
| `aten::conv3d` | 680 | 0 | 0 |
| `aten::conv2d` | 129 | 809 | 809 |
| `aten::_slow_conv2d_forward` | 129 | 809 | 809 |

The 680 CausalConv3d calls are exactly the calls converted to Conv2D; the 129
2-D resample convolutions were already Conv2D in all arms. This confirms both
the **actual dispatch** and the removal of the `slow_conv_dilated3d/vol2col`
path. Profiler summaries: `W7900_PROFILE_SUMMARY.md` and
`bench/results/qir-upstream-vae-1.0/prof_*.json`.

## 5. Native ComfyUI VAEDecode workflow

A real ComfyUI server was started from the B source and from the C source on
port 8199. The workflow used only native nodes:

`VAELoader → LoadLatent (qsafe_*.latent) → VAEDecode → SaveImage`.

The frozen `.pt` latents were converted losslessly to native `LoadLatent`
safetensors (`latent_format_version_0`, float32 tensor). No QIR custom node and
no direct `F.conv2d` microbenchmark was used for this gate.

| Arm | Res | execution | pixels vs harness | pixel SHA-256 |
|---|---:|---|---|---|
| B | 1024² | success | exact | `7000d052…e301f` |
| B | 2048² | success | exact | `53c5e1ab…32c1c2` |
| C | 1024² | success | exact | `7000d052…e301f` |
| C | 2048² | success | exact | `53c5e1ab…32c1c2` |

The PNG bytes include ComfyUI metadata and are not used as the equality test;
decoded RGBA pixel arrays were compared directly and match byte-for-byte.

## 6. Output correctness (raw float and pixels)

| Comparison | Res | Raw bitwise | pixel exact | MAE | PSNR | SSIM | Alpha exact |
|---|---:|---|---|---:|---:|---:|---|
| B vs A | 1024² | YES | YES | 0 | inf | 1.0 | YES |
| C vs A | 1024² | YES | YES | 0 | inf | 1.0 | YES |
| B vs A | 2048² | YES | YES | 0 | inf | 1.0 | YES |
| C vs A | 2048² | YES | YES | 0 | inf | 1.0 | YES |

No NaN/Inf. Output range is within [0,1]. The VAE produces RGBA (4 channels);
alpha was compared independently and is exact.

## 7. Qualification gates

| Gate | Verdict | Evidence |
|---|---|---|
| G1 numerical correctness | **PASS** | bitwise full-VAE output, FP64 reference, C01–C07 |
| G2 engineering contract | **C PASS; B FAIL (CPU path)** | C08, pytest_B.log |
| G3 native ComfyUI workflow | **PASS** | native B/C runs, pixel exact |
| G4 measurable W7900 improvement | **PASS** | 44.4 % / 37.2 % |
| G5 no regression from safety guards | **PASS / NO_ESTABLISHED_DIFFERENCE** | B vs C within noise |
| G6 no OOM / execution failure | **PASS** | all 72 decodes completed |

## 8. Limits

* Only the Qwen-Image 2.1 WanVAE BF16 path was validated. MiniMax, CogVideo,
  FP16/FP32 VAE, quantized VAEs, Windows, RDNA4 and NVIDIA were not validated.
* The 2048² result uses the 48 GB W7900 Dual Slot; no memory-pressure tiling was
  exercised.
* The performance result is a VAE-only decode measurement on frozen latents; it
  does not include DiT sampling.
* B's CPU fallback gap is a contract finding, not a reproduced wrong image.
