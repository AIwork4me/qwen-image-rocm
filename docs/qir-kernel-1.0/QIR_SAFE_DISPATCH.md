# QIR-Safe Dispatch Contract

`QIR-S1-FUSED-QKV` is a **research profile**, not a production default.

## Gates

| Gate | Check | Failure behavior |
|---|---|---|
| explicit opt-in | `QIR_FUSE_QKV=1` | node inert |
| GPU architecture | report `gfx1100` from torch; W7900 measurements only | no claim for other GPUs |
| dtype | INT8 `TensorWiseINT8Layout` or BF16 weights | mixed dtype/layout raises; ComfyUI call fails closed |
| quantization semantics | all three projections same layout, convrot flag and group size | raises `QIR fused QKV: mixed ...` |
| shape | fused output divisible by 3 | internal check; otherwise no fusion |
| memory | `replace` mode frees the three source weights | `duplicate` mode is forbidden on 24 GB |
| fallback | unset env var | original three-GEMM path |

## Admission state

- Tier S numerical qualification (fixed conditioning, 8/8 steps bitwise,
  pixels identical for INT8 and BF16).
- Pre-registered performance gate: **FAIL** (1.46% DiT < 2.0%; E2E CI includes
  zero). Therefore the repo default and the frozen Windows/Linux profiles are
  unchanged; the profile is published as QIR-S1 research evidence.
- Forced CK is Tier R and must not be combined into a "Safe" profile.
