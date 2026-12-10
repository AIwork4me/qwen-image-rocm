# NATIVE_ROCM102_INSTALLATION_LOG

Work package: **R02 — Windows Native ROCm 10.2 environment recovery**
Mission: QIR-XTX-1.1
Track: Windows Native, AMD Radeon RX 7900 XTX 24GB, gfx1100
Status: installed and physically gated (see `R02_GATE_VERDICT.json`)

## 1. What was actually installed

| Component | Version | Evidence |
|---|---|---|
| ROCm SDK (`rocm-sdk-core` / `-libraries` / `-device-gfx1100`) | **10.2.0** | `NATIVE_ROCM102_ENVIRONMENT_LOCK.json` |
| HIP runtime | **7.17.26434** (`hipRuntimeGetVersion` = 71726434) | same |
| PyTorch | **2.14.0+rocm10.2.0** | same |
| rocBLAS | **5.8.0.8faffed0f** | `rocblas_get_version_string` |
| MIOpen | **3.6.2** | `miopenGetVersion` |
| hipBLASLt | library present, `hipblasLtGetVersion` returned no value (recorded as `hipblaslt_version: ""`) | `NATIVE_LOADED_DLL_IDENTITY.json` |
| Python | 3.12.10 | venv |
| GPU | RX 7900 XTX, gfx1100, 25,753,026,560 B, runtime `multiProcessorCount` 48 (WGP basis) | `NATIVE_ROCM102_ENVIRONMENT_LOCK.json` |

This confirms the mission's versioning warning: **ROCm SDK 10.2.0 ships a HIP runtime numbered 7.17.x**. A guard that promotes the HIP major version to the SDK version would wrongly reject this environment, and a guard that accepts a matching HIP would wrongly approve a non-10.2 SDK.

## 2. Installation source (official, verified before use)

- `ROCm/TheRock` tag `therock-10.2`, file `RELEASES.md` — multi-arch release instructions, stable index `https://stable.repo.amd.com/rocm/whl-next/`.
- `SUPPORTED_GPUS.md` at the same tag — RDNA3 `gfx1100` marked supported on Windows.
- Package index queried directly before install: `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx1100` = `10.2.0` win_amd64; `torch` / `amd-torch-device-gfx1100` = `2.14.0+rocm10.2.0` cp312 win_amd64.

Wheel SHA-256 values are recorded in `WHEELHOUSE_MANIFEST.json`.

## 3. Isolation

- Dedicated venv: `C:\Users\Rocm\Desktop\Meng\envs\qir-native-rocm102`
- The pre-existing ROCm 7.14.1 environment (`C:\P19\venv`) was **not modified** and still imports `torch 2.12.0+rocm7.14.1`, HIP `7.14.60850`, GPU available (re-verified after the 10.2 install).
- No system-wide DLL replacement, no PATH change, no driver change, no reboot.

## 4. Deviations forced by the host sandbox (recorded, not hidden)

1. `python -m venv` failed at `ensurepip` in this sandbox. The venv was created with `--without-pip` and pip 25.0.1 was copied from the base interpreter, then all packages were installed **offline** with `--no-index --find-links`.
2. The `rocm` metapackage is distributed as an sdist whose build writes files that the sandbox ACL layer denies. Its pure-python payload (`src/rocm_sdk`, 11 files) was extracted from the verified sdist into site-packages with a manually written `rocm-10.2.0.dist-info/METADATA` taken from the sdist `PKG-INFO`. This is byte-identical package content, not a stub.
3. `numpy` was copied from the base interpreter (2.5.5) because the CDN link was degraded; only the wheel for the ROCm stack was fetched from AMD.

None of these touch the ROCm libraries themselves; DLL identity is recorded by SHA-256 in `NATIVE_LOADED_DLL_IDENTITY.json`.

## 5. Physical gate

`gate_runner.py` executed each check in an isolated subprocess (a GPU fault in one check cannot poison the others):

device enumeration, library identity + hashes, small HIP kernel, H2D/D2H roundtrip, device synchronisation, BF16 GEMM, FP32 control GEMM, rocBLAS BF16 path, hipBLASLt BF16 path, TunableOp availability, SDPA backend matrix, Conv2D, Conv3D, loaded-module dispatch observation.

Results are in `NATIVE_CAPABILITY_MATRIX.csv` and `gate/GPU_HEALTH.json`.

Headline observations:

- HIP kernels, H2D/D2H and BF16/FP32 GEMM all execute on gfx1100 under ROCm 10.2.
- **Fused SDPA is still not usable**: MATH executes; `FLASH_ATTENTION` and `EFFICIENT_ATTENTION` fail with `hipErrorInvalidImage` ("device kernel image is invalid"), which is a *different* failure from ROCm 7.14.1's `hipErrorInvalidValue`. `CUDNN_ATTENTION` reports "No available kernel"; the default SDPA path also fails.
- First use of a math library in a fresh process is very slow (tens of seconds), so single-shot timings from the capability probe are **not** performance results; R08 uses a warmed, repeated protocol.

## 6. Reproduction

```powershell
# 1. wheelhouse (official stable index, see WHEELHOUSE_MANIFEST.json)
# 2. venv + offline install
powershell -File scratch\r02_install.ps1        # records pip list / freeze
# 3. physical gate
envs\qir-native-rocm102\Scripts\python.exe scratch\gate\gate_runner.py `
    --out campaign\qir-xtx-1.1\environment\gate --timeout 420
# 4. environment lock + verdict
envs\qir-native-rocm102\Scripts\python.exe scratch\gate\r02_assemble.py `
    campaign\qir-xtx-1.1\environment campaign\qir-xtx-1.1\environment\gate
```

## 7. Not claimed

- No WSL2 environment exists yet (R03 pending, elevation required).
- No product qualification: this is a research environment.
- No statement that ROCm 10.2 restores fused attention; the gate shows the opposite on this host.
