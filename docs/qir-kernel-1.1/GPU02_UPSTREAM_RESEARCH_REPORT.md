# GPU02 — Upstream Reproduction & Competitive Baseline

## Sources (metadata in `docs/qir-kernel-1.1/upstream/UPSTREAM_METADATA.json`)

| Repo / PR | Commit | License | HW | Mechanism | Local result |
|---|---|---|---|---|---|
| comfy-kitchen #338 | faeeaf9a | Apache-2.0 | gfx1151 | Dual-M, XOR LDS, coalesced staging | XOR +4.9% bitwise; Dual-M no gain; staging −1.5% |
| comfy-kitchen #340 | 676faff9 | Apache-2.0 | gfx1100 MiniMax | 256-row tile, grouped ordering | 87.7–88.4 TOPS, no gain |
| comfy-kitchen #69 | a7899090 | Apache-2.0 | RDNA | Triton shallow pipeline/autotune | Triton not competitive on these shapes (see B06) |
| comfy-kitchen #380 | f70a5fe8 | Apache-2.0 | gfx1201 | big-tile staging race fix | N/A on 0.2.40/gfx1100; covered by mutation gate |
| rocBLAS/Tensile | 5.2.70204 | MIT | gfx1100 | solution index | 56.4/69.8/74.4 TFLOPS BF16 |
| hipBLASLt | 1.2.70204 | MIT | gfx1100 | heuristic algo | 52.0/37.2 TFLOPS |
| AOTriton | runtime | BSD-3 | gfx1100 | flash attention | block0 only; default path |
| flash-attention-rdna3 | GitHub | BSD-3/MIT | RDNA3 | Triton flash | not integrated; no exact Qwen 2.1 support found |
| ComfyUI-INT8-Fast-ROCM | GitHub | check repo | RDNA | INT8 fast path | referenced, not a drop-in for 2.1 |

## PR #338 XOR swizzle — reproduced

The upstream mechanism is a 128-byte-stride LDS with `chunk ^ (row & 7)` and
aligned 128-bit fragment reads. Implemented independently for gfx1100:

- bitwise identical to comfy-kitchen INT8 GEMM on all tested shapes;
- gate_up 86.0→90.3 TOPS, down 85.2→88.8, square 80.8→85.4.
- ISA: 48 `ds_load_b128` vs 48 `ds_load_2addr_b64` in the padded kernel; no spills.

## PR #338 dual-M — correct, negative

The first port exposed two bugs: the warp grid must be `wm=wl/2, wn=wl%2` for
8 warps of 4×2 (not 2×4), and both A/B stagers must use the half-local thread id.
After the fix the output is bitwise correct, but gate_up is 87.4 TOPS vs 90.3 for
mono-M. 512 threads × 170 VGPR and the shared-B synchronization do not pay off.

## PR #340 256-row — negative on Qwen shapes

256×128×128 with 8 or 16 waves: 87.7–88.4 TOPS. The MiniMax-specific (N,K) gate
was not copied; the method was ported to the Qwen shapes. Larger tiles lower
occupancy and do not improve the already LDS-fed pipeline.

## PR #380 staging race — not applicable, but mutation-tested

0.2.40 has no `gemm_int8_big_tiled_kernel`; the gfx1100 path uses ordinary vector
loads. A deliberate missing-barrier config (cfg43) is included in the mutation
gate so any future inline-asm loader must fail closed.

## PR #69 Triton — B06

`comfy_kitchen` Triton int8_linear was measured on the same shapes (see
`COMPETITIVE_KERNEL_SCOREBOARD.csv`). It did not beat the native HIP WMMA path;
the RDNA-aware shallow-pipeline pool is therefore not adopted for QIR.

## No mixed-patch claim

Each upstream method was tested as a single change. XOR, dual-M, 256-row and
coalesced staging are reported separately; no combined number is attributed to a
single technique.
