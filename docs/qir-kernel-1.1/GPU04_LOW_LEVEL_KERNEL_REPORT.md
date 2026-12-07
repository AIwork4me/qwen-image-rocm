# GPU04 — LDS, Register and Software Pipeline Deep Optimization

## ISA evidence (see ISA_ANALYSIS.md)

| | XOR 128 g16 | Pad 128 g4 |
|---|---:|---:|
| v_wmma_i32_16x16x16_iu8 | 64 | 64 |
| ds_load_b128 | 48 | 0 |
| ds_load_2addr_b64 | 0 | 48 |
| ds_store_b128 | 16 | 0 |
| ds_store_2addr_b64 | 0 | 16 |
| s_barrier | 3 | 3 |
| VGPR | 176 | 180 |
| scratch spill | 0 | 0 |
| occupancy (blocks/WGP) | 2 | 1 |

The real kernel contains WMMA, not a scalar fallback. No spills. The XOR layout
turns fragment and staging accesses into 128-bit aligned LDS instructions.

## Individual techniques

| Technique | Reference | Single change | Result | Verdict |
|---|---|---|---|---|
| LDS padding 8 B | upstream | pad | baseline 86 | reference |
| XOR swizzle + aligned 128-bit | pad | XOR | 90.3, bitwise | **PASS** |
| Coalesced staging | thread-major | thread-strided | 87.4 (−1.5%) | NEGATIVE |
| BK 64 | BK128 | BK64 | 82.3 | NEGATIVE |
| BK 256 | BK128 | BK256 | 79.9 (64 KiB LDS, occupancy 1) | NEGATIVE |
| 4×4 TM4TN4 | 4×2 TM2TN4 | warp tile 64×64 | 88.1 | NEGATIVE |
| Double-buffered LDS | single buffer | 2×LDS | 82.2 (occupancy 1) | NEGATIVE |
| 256-row / dual-M | 128-row | larger tile | 87–88 | NEGATIVE |
| Grouped ordering | g4 | g8/g16 | ±0.3% | NO GAIN |
| Barrier count | 2/K-tile | double buffer 1/K-tile | slower due to LDS | NEGATIVE |

## Register / occupancy

- 128×128 8-wave: 176 VGPR, 32 KiB LDS, 2 resident blocks/WGP, 8 waves each.
- 128×128 16-wave 4×4: 176 VGPR, 2 blocks, no gain.
- 256×128 16-wave: 188 VGPR, 49 KiB LDS, 1 block.
- No config achieved >90.3 TOPS; the pure MMA probe caps at 100.1 and LDS-fed at 94.2.

## Conclusion

The winning kernel is the smallest change with the largest measured effect: keep
the 128-row mono-M schedule, replace the padded LDS with a 128-byte XOR swizzle
and aligned 128-bit fragment loads. Larger tiles and deeper pipelines lose to
occupancy/LDS pressure on gfx1100.
