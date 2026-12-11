#!/bin/bash
# 10_validate_native_linux.sh -- G7 precondition + R00 identity on native Linux.
source "$(dirname "$0")/_common.sh"
log "native Linux validation"
log "kernel: $(uname -a)"
[ -e /dev/kfd ] || { log "G7 FAIL: /dev/kfd absent -- this is not a native AMD GPU Linux host (or driver missing)"; exit 40; }
log "amdgpu module: $(lsmod 2>/dev/null | grep -w amdgpu || echo 'not in lsmod (builtin or missing)')"
log "rocm-smi:"; rocm-smi 2>&1 | head -20 | tee -a "$LOG" || true
bash "$QIR_HOME/scripts/01_validate_gpu.sh"
rc=$?
[ "$rc" = 0 ] || fail "R00 failed on native Linux" 41
log "G7 precondition PASS: KFD present and R00 numeric PASS."
log "Still required: debug-graph (05), first image (04), 1024/2048 benchmarks (06), ComfyUI A/B (07), quality (08)."
