# ISA Analysis — gfx1100 INT8 WMMA kernel

Command: `hipcc -O3 -std=c++17 --offload-arch=gfx1100 -S qir_gemm.hip`.
Counts are static instruction counts of the main loop body (K loop is dynamic, 32
iterations at K=4096/BK=128); they exclude the epilogue prologue.

| Instruction | XOR g16 | Pad g4 |
|---|---:|---:|
| v_wmma_i32_16x16x16_iu8 | 64 | 64 |
| ds_load_b128 | 48 | 0 |
| ds_load_2addr_b64 | 0 | 48 |
| ds_store_b128 | 16 | 0 |
| ds_store_2addr_b64 | 0 | 16 |
| global_load_b128 (staging) | 16 | 16 |
| s_barrier | 3 | 3 |
| v_mul_f32_e32 (epilogue) | 130 | 130 |
| VGPR (function metadata) | 176 | 180 |
| scratch spill | 0 | 0 |

- WMMA is emitted as `v_wmma_i32_16x16x16_iu8` (gfx11 spelling).
- LDS is emitted as `ds_load_b128`/`ds_store_b128` in XOR, and
  `ds_load_2addr_b64`/`ds_store_2addr_b64` in the padded path.
- `global_load_b32` (128) in the body are epilogue scale loads and address setup.
- No scratch load/store: no register spill in either winner or baseline.
- Occupancy from HIP: XOR 2 blocks/WGP (176 VGPR, 32 KiB LDS), pad 1 block
  (180 VGPR, 34 KiB LDS). This is the second source of the XOR gain.
