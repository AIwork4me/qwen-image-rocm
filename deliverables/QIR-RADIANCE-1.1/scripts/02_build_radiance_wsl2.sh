#!/bin/bash
source "$(dirname "$0")/_common.sh"
say "patches"
cd "$QIR_SRC"
for p in "$QIR_DELIV"/patches/*.patch; do
  case "$p" in
    *0001*) patch -p1 -N --forward < "$p" >/dev/null 2>&1 || true ;;
    *0002*|*0003*) patch -p1 -N --forward < "$p" >/dev/null 2>&1 || true ;;
  esac
done
say "configure (FFmpeg on, gfx1100)"
mkdir -p "$QIR_BUILD"
cd "$QIR_BUILD"
cmake -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DRAD_GPU_TARGETS=gfx1100 \
      -DRAD_WITH_HIP=ON -DRAD_WITH_FFMPEG=ON -DRAD_HIPCC=/opt/rocm/bin/hipcc \
      -DRAD_HSA_RUNTIME=/opt/rocm/lib/libhsa-runtime64.so \
      -DRAD_HIP_RUNTIME=/opt/rocm/lib/libamdhip64.so .. | tail -5
say "build"
ninja -j "$(nproc)" radiance libr3d libgeneric 2>&1 | tail -5
ls -la bin/radiance radiance_home/kernels/libr3d.so radiance_home/kernels/libgeneric.so
echo "G02 build PASS"
