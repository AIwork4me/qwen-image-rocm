# Actual INT8 WMMA on gfx1100 — kernel-level proof

**Scope.** Radiance's own `libr3d/r3d_gemm_i8a8.hip` (the production `gemm_nt_q` i8a8/i8a8h
kernel at commit `be9bcf820d64efac4bb60975dd13c68537d2da58`) was compiled for `gfx1100` and executed on the physical RX 7900 XTX.
This is **not** an engine run: the Radiance server cannot run on this Windows host, and on gfx1100
the Qwen-Image graph has no native device rows for 17 of its ops (RD00), so it would place them on
libavx (host). It proves the ISA and the kernel, not the model.

## 1. Compiled code object
- Compiler: AMD clang 23.0.0 (ROCm 7.14.1 SDK), `--offload-arch=gfx1100 -O3`.
  Radiance itself requires Linux ROCm 10.1/7.2; this Windows compiler/runtime pair is used only
  as a kernel harness and is labelled as such.
- Code object: `bench/results/qir-radiance-0.1/r3d_gemm_i8a8.gfx1100.o`
  SHA-256 `b63bd1bd5050c90b58a61a78fd81e4c142cab28ea8914218c0b62b79bd44329b`.
- **176** `v_wmma_i32_16x16x16_iu8` instructions across six specialisations:
  `gemm_i8a8_tile_kernel<NT>` and `gemm_i8a8_wmma_kernel<NT,MT>` for NT=0/1, MT=1/2.
- Disassembly: `bench/results/qir-radiance-0.1/r3d_gemm_i8a8.gfx1100.disasm.txt`.

Sample:
```
v_wmma_i32_16x16x16_iu8 v[129:136], v[9:12], v[37:40], v[1:8] neg_lo:[1,1,0]
```

A minimal intrinsic probe (`wmma_intrinsic_probe.hip`, one call of the same builtin) emits the
same instruction on gfx1100 (`wmma_intrinsic.gfx1100.disasm.txt`), so the operand signedness
selectors are the kernel's (`neg_lo:[1,1,0]`, both operands signed).

## 2. Dispatch
- The probe drives Radiance's own `r3d_rad_gemm_nt_q_i8a8` RadArgs shim and its launchers.
- 14 shapes x (1 correctness + 3 warm-up + 10 timed) = **196 dispatches**; every one uses
  `gemm_i8a8_*_wmma_kernel`, because the i8a8 row has a single WMMA arm (there is no BF16
  fallback inside this row). No fallback dispatch was observed or possible.
- Raw output: `bench/results/qir-radiance-0.1/i8a8_probe.r714.out`
  SHA-256 `9f7699c2929b28771ceefbfe4f9d7746b3abd6c522d7de0f15ba08ef80261828`.

## 3. Numerics
Four shapes (`M=1`, `16`, `17`, `128`) were checked against an independent CPU implementation
of the documented group law (`sum_k a*b` in i32, then `(sub * a_scale) * b_scale` in f32 in
ascending group order, then bf16 store): **200 of 200 outputs bit-identical**, max absolute
error `0.0`, max relative error `0.0`. This is the kernel's own exactness contract, not a
Contract-E qualification of the model.

## 4. Performance on gfx1100 (RX 7900 XTX, 24 GB)
| case | M | N | K | ms | TOPS |
|---|---:|---:|---:|---:|---:|
| te_qkv_1024 | 1024 | 6144 | 4096 | 1.1047 | 46.66 |
| dit_qkv_1024 | 4096 | 12288 | 4096 | 9.4461 | 43.65 |
| dit_gateup_1024 | 4096 | 24576 | 4096 | 15.0400 | 54.83 |
| dit_down_1024 | 4096 | 4096 | 12288 | 8.6754 | 47.53 |
| dit_attnout_1024 | 4096 | 4096 | 4096 | 2.2437 | 61.25 |
| dit_qkv_2048 | 16384 | 12288 | 4096 | 30.8620 | 53.44 |
| dit_gateup_2048 | 16384 | 24576 | 4096 | 57.8301 | 57.04 |
| dit_down_2048 | 16384 | 4096 | 12288 | 31.2208 | 52.83 |
| dit_attnout_2048 | 16384 | 4096 | 4096 | 11.0345 | 49.82 |

Per DiT block at 1024²: qkv 9.446 + gate_up 15.040 + down 8.675 + attn_out 2.244 = 35.41 ms;
x32 blocks = **1.133 s/step of GEMM alone**, i.e. **22.7 s for 20 steps** before attention,
TE, VAE or sampling overhead. At 2048²: 130.95 ms/block x32 = 4.190 s/step, i.e. **167.6 s for
40 steps** of GEMM alone. These are kernel-level extrapolations, not engine timings.

The kernel reaches 43.7–61.3 TOPS on 1024² shapes and 49.8–57.0 TOPS on 2048² shapes. The
prior same-GPU BF16 stock GEMM baseline is ~94.7 TFLOPS (QIR-XTX-1.1, 18 shapes). INT8 WMMA is
therefore **real but not faster per operation** in this kernel as compiled; the benefit, if any,
must come from halved weight bytes and fusion, not from WMMA throughput.

## 5. Tune-axis check
The row has `nt`/`wv`/`sk` tune axes. The probe ran the untuned default (`nt=0`, `wv=8`, `sk=1`)
and `nt=1`. `nt=1` was slower on three of four 1024² GEMMs (qkv 35.6 vs 43.7 TOPS, down 38.1 vs
47.5, attn_out 54.0 vs 61.3); the tuned engine could recover some of the gap, not all of it.
