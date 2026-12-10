# Evidence index

- `../../bench/results/qir-radiance-0.1/r3d_gemm_i8a8.gfx1100.o` — the compiled kernel code object.
- `.../*.disasm.txt` — 176 `v_wmma_i32_16x16x16_iu8` instructions.
- `.../i8a8_probe.r714.out` — 14 shapes, real gfx1100 timings.
- `.../rad_container_header.json` — the real .rad header and tensor classes.
- `../../campaign/qir-radiance-0.1/rd00/RDNA3_KERNEL_COVERAGE.csv` — the 17 missing ops.
- `../../campaign/qir-radiance-0.1/rd00/ENVIRONMENT_PROBE.json` — WSL2/admin/Docker state.

Hashes are in `ARTIFACT_MANIFEST.json`.
