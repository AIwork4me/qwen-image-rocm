# U02 — Minimal Sufficient Correctness Qualification

All tests were executed on the physical W7900 (`gfx1100`, BDF 0000:23:00.0)
with the exact PR #17906 source described in `UPSTREAM_RECONCILIATION.md`.
No mock kernel is used as evidence. The dispatch counter used in unit tests only
wraps the real `F.conv2d` symbol to count calls; the wrapped operation still
executes on the GPU.

## Pre-registered tolerances

| Comparison | rtol | atol |
|---|---:|---:|
| FP64 CPU reference vs BF16 GPU | 2e-2 | 2e-2 |
| BF16 GPU Conv2D vs BF16 GPU Conv3D | 2e-2 | 2e-2 |
| FP32 CPU fallback check | 1e-5 | 1e-5 |

These values were fixed before any result was observed and were not relaxed.

## Required case matrix

| ID | Case | Arm C (safe) | Arm B (#17906) | Arm A (3D baseline) |
|---|---|---|---|---|
| C01 | T=1, kt=1, BF16 HIP | PASS, fast path = 1 | PASS, fast path = 1 | N/A, no fast path |
| C02 | T=1, causal_zero, original kt=3, sliced to 1 | PASS, fast path = 1 | PASS, fast path = 1 | N/A |
| C03 | Spatial stride/dilation/groups | PASS, numerical match | PASS | N/A |
| C04 | weight cast + weight patch + bias patch | PASS, fast path = 1 | PASS | N/A |
| C05 | T>1 | PASS, fast path = 0 | PASS, fast path = 0 | PASS, fast path = 0 |
| C06 | T=1 with real temporal cache | PASS, fast path = 0 | PASS, fast path = 0 | PASS, fast path = 0 |
| C07 | non-zero temporal padding / non-zeros mode | PASS, fallback | PASS, fallback | PASS, fallback |
| C08 | CPU / non-applicable dtype / quantized | **PASS** (CPU fallback; FP16/FP32 fallback) | **FAIL** (CPU takes Conv2D) | PASS |

Raw pytest logs: `bench/results/qir-upstream-vae-1.0/pytest_C.log` (8 passed)
and `pytest_B.log` (7 passed, 1 failed at C08). The B failure is the only
engineering-contract defect reproduced in this mission.

### C08 detail (B)

On a ROCm build, `torch.version.hip` is a non-None string regardless of tensor
device. B's guard does not test `input.device.type`, so this real CPU call:

```python
conv = disable_weight_init.Conv3d(4, 6, (1, 3, 3), padding=(0, 1, 1))
y = conv(x_cpu, autopad="causal_zero")
```

was routed through `F.conv2d` (counter = 1). C is routed through the original
`F.conv3d` (counter = 0) and matches the CPU reference exactly. This is a
behavioral boundary violation, not a demonstrated output error on the tested
model. It is safe to fix with the U01 guard.

The quantized-weight case is **NOT_RUN**: constructing a real
`QuantizedTensor` convolution weight requires a quantization path that is not
part of the Wan BF16 VAE execution. C nevertheless excludes that type at the
guard level, as #16524 proposed.

## Mutation tests (test sensitivity)

The suite includes three mutation checks:

| Mutation | Detection |
|---|---|
| Use the first temporal tap instead of the last causal tap | numerical comparison fails (`test_C02`) |
| Ignore a real temporal cache and use the singleton path | fallback assertion fails if the cache branch is bypassed (`test_C06`) |
| Drop groups/stride/dilation | numerical comparison or shape contract fails (`test_C03`) |

These prove the tests can detect the exact failure modes named in the mission.
No failing test was skipped to obtain a PASS.

## Independent mathematical reference (real VAE weights)

The guard was also checked against FP64 CPU Conv3D using real checkpoint
weights, with production spatial sizes on GPU and a 16×16 crop for the FP64
reference. Metrics are in
`bench/results/qir-upstream-vae-1.0/W7900_OPERATOR_NUMERICS.csv`.

| Layer | Conv3D vs Conv2D on W7900 BF16 | GPU BF16 vs FP64 CPU |
|---|---|---|
| `decoder.conv1` (1152,64,1,3,3) @128² | bitwise equal, max=0 | max abs 0.0282, rel-L2 0.235 % |
| `decoder.middle.0.residual.2` (1152,1152,1,3,3) @128² | bitwise equal, max=0 | max abs 0.1210, rel-L2 0.235 % |
| `decoder.head.2` (4,144,1,3,3) @2048² | bitwise equal, max=0 | max abs 0.0111, rel-L2 0.197 % |

No NaN or Inf was produced. `torch.testing.assert_close` (rtol=2e-2,
atol=2e-2) passed for all three GPU comparisons.

## Full-decoder result

B and C produced **raw-tensor bitwise identical** output to the Conv3D baseline
A for both frozen real latents, not merely identical uint8 pixels:

| Resolution | A/B/C raw SHA-256 (first 32) | `torch.equal` | Pixel bytes | PSNR | SSIM | Alpha |
|---|---|---|---|---:|---:|---|
| 1024² | `b43d67dd6f79275ec3c5ee20c92e2cdd` | yes (B, C vs A) | exact | ∞ | 1.0 | exact |
| 2048² | `49f5fbe410999890b0d90eb83c561ad2` | yes (B, C vs A) | exact | ∞ | 1.0 | exact |

The full tensor hashes are in the numerical scoreboard and the raw outputs were
retained locally with SHA-256 in `ARTIFACT_MANIFEST.json`. `PSNR = inf` is
recorded as the string `inf` in CSV/JSON, never as a finite placeholder.

## Verdict

* Mathematical equivalence: **PASS** for T=1, kt=1, zero temporal padding, no
  cache, matching spatial stride/padding/dilation/groups/bias/dtype.
* Numerical equivalence: **PASS**; stronger than required (raw bitwise) on the
  tested Wan BF16 model at 1024² and 2048².
* Pixel-byte equivalence: **PASS**.
* Engineering contract: **PASS for C**, **FAIL (CPU fallback) for B** at this
  head. B remains numerically qualified for the Wan BF16 GPU path.
