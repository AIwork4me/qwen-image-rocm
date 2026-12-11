#!/bin/bash
# QIR-RADIANCE-1.1 -- shared environment for the one-click scripts.
set -o pipefail
export QIR_WORK=${QIR_WORK:-/home/rocm/qir}
export QIR_SRC=${QIR_SRC:-$QIR_WORK/src/radiance-2.9.0}
export QIR_BUILD=${QIR_BUILD:-$QIR_SRC/build}
export QIR_MODEL=${QIR_MODEL:-$QIR_WORK/models/qwen-image-2.1-iq8r.rad}
export QIR_DELIV=${QIR_DELIV:-/mnt/c/Users/Rocm/Desktop/Meng/repo/deliverables/QIR-RADIANCE-1.1}
export RADIANCE_HOME=${RADIANCE_HOME:-$QIR_BUILD/radiance_home}
export HSA_ENABLE_DXG_DETECTION=1
HOST=http://127.0.0.1:${PORT:-8000}
say() { printf '\n=== %s ===\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# The DXG driver releases a killed process's VRAM after a moment; loading the model into a card that
# still shows the old allocation fails with a misleading out-of-memory.
stop_server() {
  pkill -f "bin/radiance --config" 2>/dev/null
  sleep 2
}
wait_vram() {  # bytes of free VRAM above $1 MiB, up to ~90 s
  local want=${1:-23000} f
  for i in $(seq 1 90); do
    f=$(HSA_ENABLE_DXG_DETECTION=1 "$QIR_WORK/w01/free_vram" 2>/dev/null | sed -n 's/.*free \([0-9]*\) MiB.*/\1/p')
    if [ -n "$f" ] && [ "$f" -gt "$want" ]; then echo "vram_free=${f}MiB (${i}s)"; return 0; fi
    sleep 1
  done
  echo "vram_free=${f:-?}MiB (gave up)"; return 1
}

start_server() {  # $1 log file, $2 yaml (default /tmp/qir_check.yaml)
  local log=${1:-/tmp/qir_check.log} yaml=${2:-/tmp/qir_check.yaml}
  cd "$QIR_BUILD"
  nohup setsid ./bin/radiance --config "$yaml" > "$log" 2>&1 &
  for i in $(seq 1 180); do
    if curl -sf -m 2 $HOST/health > /tmp/qir_health.json 2>/dev/null; then
      echo "health after ${i}s: $(cat /tmp/qir_health.json)"; return 0
    fi
    pgrep -f "bin/radiance --config" >/dev/null || { tail -20 "$log"; return 1; }
    sleep 1
  done
  return 2
}
