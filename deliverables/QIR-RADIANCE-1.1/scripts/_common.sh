#!/bin/bash
# QIR-RADIANCE-1.1 -- shared environment for the one-click scripts.
# Override any of these from the environment; the defaults are this machine's.
set -o pipefail
export QIR_WORK=${QIR_WORK:-/home/rocm/qir}
export QIR_SRC=${QIR_SRC:-$QIR_WORK/src/radiance-2.9.0}
export QIR_BUILD=${QIR_BUILD:-$QIR_SRC/build}
export QIR_MODEL=${QIR_MODEL:-$QIR_WORK/models/qwen-image-2.1-iq8r.rad}
export QIR_DELIV=${QIR_DELIV:-/mnt/c/Users/Rocm/Desktop/Meng/repo/deliverables/QIR-RADIANCE-1.1}
export RADIANCE_HOME=${RADIANCE_HOME:-$QIR_BUILD/radiance_home}
export HSA_ENABLE_DXG_DETECTION=1
export RADIANCE_AQL_HOST_KARGS=${RADIANCE_AQL_HOST_KARGS:-0}
HOST=http://127.0.0.1:${PORT:-8000}
say() { printf '\n=== %s ===\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
