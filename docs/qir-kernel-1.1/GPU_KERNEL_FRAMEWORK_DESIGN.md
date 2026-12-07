# GPU Kernel Qualification Framework v1

Path: `bench/qir_kernel_lab/`. It is a research platform, not a one-off script set.

## Layers

- **L0 capability** (`cli capability`): gfx/WGP/WMMA/LDS/VGPR/occupancy per config.
- **L1 numerical** (`lab.verify`): independent int64 integer reference on sampled
  rows/cols, int32 range check, full-tensor bitwise check vs comfy-kitchen, repeat
  stability. Candidate must pass before ranking.
- **L2 microbench** (`lab.bench`): real INT8 operands, 10 warmup + 30 timed
  iterations, hipEvent/Event, median/min/max/TOPS.
- **L3 block**: `QIR_TRACE_DIR` records every DiT forward; per-block traces exist
  in the 1.0 node (opt-in).
- **L4 DiT**: `run_ab.py` warm/cached step, full DiT, 8/40 step, AB/BA orders.
- **L5 E2E**: `matrix.py` resolution matrix, `soak11.py` stability, pixel hashes,
  LPIPS/SSIM/PSNR/OCR via `bench.qir_kernel.imagery`.

## Correctness-first autotune

1. generate configs; 2. filter by hardware (LDS/VGPR/launch bounds); 3. compile;
4. capability check; 5. numerical check; 6. repeated correctness; 7. benchmark;
8. confidence; 9. rank; 10. independent verification; 11. persist winner.

Mutation configs 40–43 (wrong scale, missing K step, skipped partial tile, missing
barrier) are run through the same verifier; they must be rejected. The autotune
ledger keeps all candidates, not only the winner.

## Experiment identity

Every record carries GPU UUID/gfx, ROCm/HIP, torch, ComfyUI, comfy-kitchen, kernel
source SHA256, built .so SHA256, model SHA256, conditioning SHA256, shape/layout,
dtype, config id, tile/group/LDS/BK, seed, and measurement contract.

## Dispatch and fallback

The opt-in ComfyUI node only replaces plain ConvRot-INT8 projections (no bias,
BF16, group 256) and the SwiGLU down projection. Everything else falls back to
comfy-kitchen. Unsupported shape/dtype/device/budget falls back, never silently
computes with a wrong layout.

## Statistics

Medians, min/max, paired A/B, AB/BA order, 5000-sample bootstrap 95% CI.
`TOPS = 2·M·N·K / GPU_seconds / 1e12`; pipeline speed is never reported as TOPS.
