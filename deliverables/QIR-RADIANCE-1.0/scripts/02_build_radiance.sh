#!/bin/bash
# 02_build_radiance.sh -- configure and build Radiance 2.9.0 for gfx1100.
source "$(dirname "$0")/_common.sh"
[ -d "$RADIANCE_SRC" ] || fail "source not found: $RADIANCE_SRC" 4
cd "$RADIANCE_SRC"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_INSTALL_PREFIX=/opt/radiance \
  -DRAD_GPU_TARGETS=gfx1100 \
  -DRAD_WITH_HIP=ON \
  -DRAD_WITH_FFMPEG=OFF \
  -DRAD_BUILD_TESTS=ON 2>&1 | tee -a "$LOG"
cmake --build build -j${QIR_JOBS:-6} --target \
  radiance libr3d libgeneric libavx libref libquant qwenimage21 rad-info 2>&1 | tee -a "$LOG"
cmake --build build -j${QIR_JOBS:-4} --target r3d_selftest 2>&1 | tee -a "$LOG"
[ -x "$RAD_BIN" ] || fail "radiance binary missing" 14
[ -f "$RADIANCE_HOME/kernels/libr3d.so" ] || fail "libr3d.so missing" 15
log "02 PASS: $RAD_BIN"
