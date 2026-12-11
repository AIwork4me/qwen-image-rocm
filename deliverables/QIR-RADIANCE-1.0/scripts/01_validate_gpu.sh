#!/bin/bash
# 01_validate_gpu.sh -- compile and run R00 physical qualification.
source "$(dirname "$0")/_common.sh"
need hipcc
TESTS="$QIR_HOME/tests/r00"
[ -d "$TESTS" ] || fail "tests/r00 missing" 4
OUT="$QIR_LOG_DIR/r00"
mkdir -p "$OUT"
cd "$OUT"
cp "$TESTS"/r00_core.hip "$TESTS"/r00_rocblas.hip . 2>/dev/null || true
log "building r00_core"
hipcc -O2 -std=c++17 --offload-arch=gfx1100 r00_core.hip -o r00_core 2>&1 | tee -a "$LOG"
log "running r00_core"
./r00_core 2>&1 | tee "$OUT/r00_core.out" | tee -a "$LOG"
grep -q '"test":"summary","status":"PASS"' "$OUT/r00_core.out" || fail "r00_core did not report PASS" 12
log "building r00_rocblas"
hipcc -O2 -std=c++17 --offload-arch=gfx1100 r00_rocblas.hip -o r00_rocblas -lrocblas -lhipblaslt 2>&1 | tee -a "$LOG"
log "running r00_rocblas"
./r00_rocblas 2>&1 | tee "$OUT/r00_rocblas.out" | tee -a "$LOG"
grep -q '"test":"summary","status":"PASS"' "$OUT/r00_rocblas.out" || fail "r00_rocblas did not report PASS" 13
log "01 PASS (evidence: $OUT)"
