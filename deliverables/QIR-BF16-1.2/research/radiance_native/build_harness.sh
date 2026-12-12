#!/usr/bin/env bash
# F05: build rad_gemm_harness with the native ROCm 10.2 toolchain (compile only, no execution).
set -eu
R=$HOME/qir/bf16/rocm102
OUT=$HOME/qir/bf16_final/radiance_harness
SRC=/mnt/c/Users/Rocm/Desktop/Meng/repo/deliverables/QIR-BF16-1.2/research/radiance_native/rad_gemm_harness.cpp
mkdir -p "$OUT"
cd "$OUT"
HIP_PATH=$R $R/bin/hipcc --offload-arch=gfx1100 -O3 "$SRC" -o rad_gemm_harness -L"$R/lib" -lamdhip64 > build.log 2>&1 || { tail -20 build.log; exit 1; }
tail -3 build.log
ls -la rad_gemm_harness
echo BUILD_OK
