# Fused QKV — Memory Overhead

## Replace mode (used for all measurements)

The custom node builds the fused weight from the three source projections and,
in the default `QIR_FUSE_QKV_MODE=replace`, sets the three source weights to
`None` **after** the fused tensor is built. The fused tensor is the same logical
bytes as the three sources concatenated, so steady-state weight memory is
unchanged:

| Profile | Source weights/block | Fused weight/block | Persistent delta |
|---|---:|---:|---:|
| INT8 | 3 × 4096×4096 × 1 B = 50.3 MB | 12288×4096 × 1 B = 50.3 MB | 0 |
| BF16 | 3 × 4096×4096 × 2 B = 100.7 MB | 12288×4096 × 2 B = 100.7 MB | 0 |

Transient build peak: one `torch.cat` copy of the fused tensor per block while
its source still exists → +50.3 MB (INT8) / +100.7 MB (BF16) for one block at a
time, plus the fused tensor's allocator block. This happens on the first
forward after load, not per denoising step.

## Duplicate mode (`QIR_FUSE_QKV_MODE=duplicate`)

Keeps the three source weights alive: +1.61 GiB persistent for INT8
(32 × 50.3 MB) and +3.22 GiB for BF16. This mode exists only for A/B memory
accounting and is **not** used by any benchmark or recommended profile.

## Measured VRAM

| Config | torch peak (MB) | device peak, median run (MB) |
|---|---:|---:|
| REF-TURBO-INT8-8 | 26,254 | 27,208 |
| QIR-S1-FUSED-QKV | 25,550 | 27,631 |

The fused run is within run-to-run allocator noise and shows **no persistent
increase**; transient device peaks are slightly higher but under +0.5 GB. The
fused weight must be freed from the source modules for 24 GB cards; retaining
both copies (duplicate mode) would consume ~1.6 GB (INT8) of the 24 GB budget
and is explicitly not recommended.
