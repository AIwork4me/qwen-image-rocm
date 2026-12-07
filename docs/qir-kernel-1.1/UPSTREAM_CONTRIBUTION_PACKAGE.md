# Upstream Contribution Package (draft, not submitted)

No third-party PR was opened. These are ready-to-submit drafts with minimal
reproducers and measured evidence on gfx1100 (W7900-class, ROCm 7.2.4).

## 1. comfy-kitchen — optional gfx11 XOR-LDS GEMM tile

**Observation:** For Qwen-Image 2.1 shapes on gfx1100, a 128×128×128 INT8 WMMA
kernel with a 128-byte XOR-swizzled LDS (`chunk ^ (row & 7)`) and aligned 128-bit
fragment reads is bitwise identical to the existing padded kernel and reaches
90.3 TOPS vs 86.0 (gate_up 4096×24576×4096), 88.8 vs 85.2 (down), 85.4 vs 80.8
(square). VGPR 176 vs 180; LDS 32 KiB vs 34 KiB; occupancy 2 vs 1 blocks/WGP;
zero spills. `v_wmma_i32_16x16x16_iu8` is present in both.

**Proposed change:** keep the existing path as the default; add the XOR tile as an
opt-in/auto-selected gfx11 config for aligned full tiles. The patch is a
self-contained alternative `gemm_wmma_kernel` instantiation, not a replacement of
the RDNA4 scheduling.

**Evidence:** `kernels/rdna3/qir_gemm.hip`, `GEMM_TILE_SCOREBOARD.csv`,
`ISA_ANALYSIS.md`, `PIXEL_HASHES.json`.

**Negative evidence to include:** dual-M (#338), 256-row (#340), BK64/256,
coalesced staging, 4×4 warp tiles and double-buffered LDS are all slower on these
shapes. The XOR tile is the only isolated win.

## 2. rocBLAS/Tensile — gfx1100 BF16 TN heuristic gap

**Observation:** on gfx1100, a fixed big TN BF16 GEMM gets 52.5/59.5/50.7 TFLOPS
from the default PyTorch/rocBLAS heuristic, but 56.4/69.8/74.4 TFLOPS with an
explicit solution index (sweep log). The best solution is consistently
`Gemm_Rocblas_-1140856079` for TunableOp on these shapes.

**Minimal reproducer:** `kernels/rdna3/rocblas_sweep.cpp` (fixed layout check with
independent integer reference and transpose negative control). Build:
`hipcc -O3 -std=c++17 rocblas_sweep.cpp -lrocblas -o rocblas_sweep`;
run `./rocblas_sweep bf16 4096 24576 4096 15`.

**Ask:** review the TN shape heuristic for gfx1100; add the solution to the
tuning cache or improve the default heuristic.

## 3. PyTorch TunableOp — document TUNING=0 for production

**Observation:** enabling TunableOp without a complete results file caused a
455 s VAE shape tuning stall in our server. With `PYTORCH_TUNABLEOP_TUNING=0` and
a pre-tuned file, BF16 40-step improves 15.7% but changes fp32 reduction order.

**Ask:** document the need to pre-tune offline and set TUNING=0; provide a
per-shape CSV example for gfx1100 TN GEMMs (our CSV is
`bench/results/qir-kernel-1.1/tunableop_results0_full.csv`, bound to
gfx1100/ROCm 7.2.4/torch 2.10).

## 4. ComfyUI — 2048² VAE is the memory peak

**Observation:** with a CPU text encoder and frozen conditioning, the 2048² DiT
uses ~9.8 GB; VAE decode spikes to 26.5 GB. Tiled VAE 1536/128 gives 21.7 GB at
+8.1 s; tile 1024 gives 13.3 GB at +10.9 s.

**Ask:** consider auto-tiling the VAE above 2048² or surfacing a memory estimate.

## 5. comfy-kitchen PR #380 — staging-race mutation test

**Observation:** the race pattern is not present in the gfx1100 0.2.40 path, but
the failure mode (missing load-completion barrier in an inline-asm loader) is easy
to reintroduce. We ship deliberate mutations (wrong scale, missing K step, skipped
partial tile, missing barrier) in `qir_gemm.hip` and require the autotuner to
reject them. This pattern can be reused as a test fixture.

## License / provenance

QIR code is an independent implementation; comfy-kitchen-derived design ideas are
Apache-2.0 and attributed in the source header. No upstream code is re-licensed.
