# Claim → Evidence Matrix

| Claim | Evidence | Strength | Scope |
|---|---|---|---|
| Tested exact #17906 head `427eebc…` | `UPSTREAM_RECONCILIATION.md`; all 1,380 head-tree blob SHA-1s verified locally | exact | W7900 |
| Physical GPU is W7900 Dual Slot 48 GB | `ENVIRONMENT.json` (IFWI `113-D7070910-100`, BDF, PCI ID, 96 CU) | physical identity | W7900 |
| 1024² reduction 44.41 % (B), 44.47 % (C) | `W7900_AB_C_SCOREBOARD.csv`, `W7900_RAW_TIMINGS.jsonl` | measured, n=10 | W7900, BF16 |
| 2048² reduction 37.19 % (B), 37.23 % (C) | same | measured, n=10 | W7900, BF16 |
| B vs C performance difference is noise | scoreboard: 0.06 pp / 0.04 pp | measured | W7900 |
| 680 Conv3D calls become Conv2D | `W7900_PROFILE_SUMMARY.md`, `prof_*.json` | profiler | 2048² |
| slow_conv_dilated3d / vol2col removed in B/C | profiler: 680→0 | profiler | 2048² |
| Raw VAE output bitwise identical | `W7900_NUMERICAL_SCOREBOARD.csv`; raw tensor SHA-256 equal | measured | both resolutions |
| Pixel RGBA identical; alpha exact | same; PSNR ∞, SSIM 1.0 | measured | both resolutions |
| Native ComfyUI workflow passes | `W7900_PHYSICAL_VALIDATION.md` §5; native PNG pixel SHA | native workflow | 1024²/2048², B/C |
| FP64 reference validated | `W7900_OPERATOR_NUMERICS.csv` | independent reference | real VAE weights |
| B changes CPU execution path | `pytest_B.log`, C08 failure | reproduced | ROCm build, CPU |
| C fixes CPU/dtype boundary | `pytest_C.log`, 8/8 passed | reproduced | W7900 + CPU |
| No OOM | all 72 decodes completed; memory table | measured | W7900 48 GB |
