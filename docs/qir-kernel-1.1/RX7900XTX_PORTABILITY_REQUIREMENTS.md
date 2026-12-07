# Linux RX 7900 XTX 24 GB Portability Requirements

Status: **GUIDE_COMPLETE / PHYSICAL NOT_QUALIFIED**. No RX 7900 XTX was available.

| Item | Classification | Requirement |
|---|---|---|
| `kernels/rdna3/qir_gemm.hip` | RECOMPILE_REQUIRED | same gfx1100 target; rebuild with target ROCm; re-run L1 bitwise & L2 |
| XOR LDS tile config | RETUNING_REQUIRED | same 48 WGP expected but verify occupancy/VGPR; sweep cfg1/3/20 |
| ComfyUI custom node | SOURCE_PORTABLE | copy `qir_gemm11`, set `QIR_GEMM11=1`, `QIR_GEMM11_LIB` |
| TunableOp CSV | RETUNING_REQUIRED | keys include GPU/ROCm/torch; regenerate on XTX, keep TUNING=0 at runtime |
| 1024² memory | MEMORY_BUDGET_REQUIRED | 13.59 GB fits 24 GB with margin; re-measure |
| 2048² memory | MEMORY_BUDGET_REQUIRED | use tiled VAE 1024 (13.26 GB) or 1536 (21.70 GB, narrow) |
| BF16 2048² | NOT_APPLICABLE | 27.9 GB > 24 GB without offload/tiling; not qualified |
| Attention | RETUNING_REQUIRED | CK int8/flash availability must be probed on the target stack |
| CPU OpenVINO TE | PHYSICAL_VALIDATION_REQUIRED | outside GPU; must be independently admitted before Contract C |
| E2E/stability | PHYSICAL_VALIDATION_REQUIRED | 100×1024 + 20×2048 on XTX, 24 GB budget, OCR, human review |

Rollback: unset `QIR_GEMM11`, `QIR_FUSE_QKV`, `PYTORCH_TUNABLEOP_ENABLED`; restore
the production ComfyUI process; no repo default was changed.
