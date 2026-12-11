#!/bin/bash
# 00_check_environment.sh -- read-only environment audit.
source "$(dirname "$0")/_common.sh"
log "QIR-RADIANCE-1.0 environment check"
log "kernel: $(uname -a)"
log "os: $(. /etc/os-release; echo "$PRETTY_NAME")"
log "dxg: $(ls -l /dev/dxg 2>&1)"
log "kfd: $(ls -l /dev/kfd 2>&1 || true)"
log "rocm: $ROCM_PATH"
log "hipcc: $(command -v hipcc || echo missing)"
log "cmake: $(cmake --version 2>/dev/null | head -1 || echo missing)"
log "ninja: $(ninja --version 2>/dev/null || echo missing)"
log "model: $MODEL_FILE"
log "source: $RADIANCE_SRC"
free -h | tee -a "$LOG"
df -h / "$HOME" | tee -a "$LOG"

rc=0
[ -c /dev/dxg ] || { log "WARN: /dev/dxg missing (WSL GPU path unavailable)"; rc=10; }
[ -e /dev/kfd ] || log "WARN: /dev/kfd missing -- Radiance AQL cannot start (expected on WSL2)"
command -v hipcc >/dev/null || { log "ERROR: hipcc missing"; rc=11; }
[ -e "$MODEL_FILE" ] || log "WARN: model not prepared ($MODEL_FILE)"
[ -d "$RADIANCE_SRC" ] || log "WARN: source not present ($RADIANCE_SRC)"

log "check rc=$rc"
exit "$rc"
