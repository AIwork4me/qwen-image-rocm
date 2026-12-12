#!/bin/bash
# Shared helpers for QIR-RADIANCE-1.0 scripts.
set -euo pipefail

: "${QIR_HOME:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${QIR_WORK:=$HOME/qir}"
: "${QIR_LOG_DIR:=$QIR_HOME/logs/$(date +%Y%m%d-%H%M%S)}"
: "${RADIANCE_SRC:=$QIR_WORK/src/radiance-2.9.0}"
: "${RADIANCE_HOME:=$RADIANCE_SRC/build/radiance_home}"
: "${MODEL_DIR:=$QIR_WORK/models}"
: "${MODEL_FILE:=$MODEL_DIR/qwen-image-2.1-iq8r.rad}"
: "${MODEL_SHA256:=99656ced8317b6dcecddeee2c14c3400c80105cb894ac1e05aec94ca215a7dfb}"
: "${MODEL_BYTES:=17324531712}"
: "${ROCM_PATH:=/opt/rocm}"
: "${RAD_BIN:=$RADIANCE_SRC/build/bin/radiance}"

mkdir -p "$QIR_LOG_DIR"
LOG="$QIR_LOG_DIR/$(basename "$0" .sh).log"
export HSA_ENABLE_DXG_DETECTION=${HSA_ENABLE_DXG_DETECTION:-1}
export PATH="$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
export RADIANCE_HOME
export QIR_HOME QIR_WORK QIR_LOG_DIR RADIANCE_SRC MODEL_DIR MODEL_FILE ROCM_PATH

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG"; }
fail() { log "FAIL: $*"; exit "${2:-1}"; }
need() { command -v "$1" >/dev/null 2>&1 || fail "missing command: $1" 2; }
require_root() { [ "$(id -u)" = 0 ] || fail "run as root (sudo)" 3; }
