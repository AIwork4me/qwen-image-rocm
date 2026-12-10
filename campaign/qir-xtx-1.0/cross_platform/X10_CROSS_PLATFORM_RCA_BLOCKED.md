# X10 — Native vs WSL2 Cross-platform RCA: **BLOCKED BY ENVIRONMENT**

## Status

| Item | Status |
|---|---|
| Common-path comparison (N0/W0/N1/W1) | **NOT_EXECUTED** |
| Best-qualified comparison (N-BEST/W-BEST) | **NOT_EXECUTED** |
| Stock vs Stock | **NOT_EXECUTED** |
| Common kernel identity | `COMMON_KERNEL_IDENTITY_NOT_ESTABLISHED` |
| Cross-platform numerical matrix | **NOT_EXECUTED** |
| Performance root causes | **NONE CONFIRMED** |
| Confounded differences | `CONFOUNDED_PLATFORM_STACK_DIFFERENCE` (no second platform exists) |

## Why

`wsl --status` exits 50 with *"Windows Subsystem for Linux has not been installed"*, and `HKCU\Software\Microsoft\Windows\CurrentVersion\Lxss` does not exist. Installing WSL2 requires administrator rights and a reboot; this session has no approval channel and the mission forbids unapproved system changes. Evidence: `campaign/qir-xtx-1.0/wsl2/X00/WSL2_TRACK_BLOCKER.json`.

## What would be required to unblock (executable plan)

1. Install WSL2 + Ubuntu 24.04 (admin, reboot).
2. Install ROCm 10.2 inside WSL (`rocm[libraries,devel]==10.2.0` or TheRock 10.2 tarball, per the official source registry).
3. Repeat X00 identity: `/dev/dxg`, `hipGetDeviceProperties`, rocBLAS/hipBLASLt sonames and SHA-256, gfx1100 code objects.
4. Run the *same* `bench/qir_xtx/common` harness with identical fixtures and hashes.
5. Only then compute Ratio W/N with matched measurement boundaries.

## What cannot be concluded

No statement about WSL2 virtualization overhead, WDDM vs Linux amdgpu behaviour, or cross-platform numerical equality can be made from this campaign. Any such statement would be fabrication.

## Windows-side facts that a future comparison can build on

* Windows: torch 2.12.0+rocm7.14.1, HIP 7.14.60850, rocBLAS 5.5.0, MIOpen 3.5.2, ComfyUI 0.43.0.
* rocBLAS BF16 GEMM is `not_implemented` on Windows; hipBLASLt is the only executable BF16 GEMM path.
* Fused SDPA backends fail (hipErrorInvalidValue); SDPA MATH works.
* Per-process dedicated VRAM peaks 22.42–22.46 GiB at both 1024² and 2048², with 2.9–4.7 GiB shared-memory spill.
