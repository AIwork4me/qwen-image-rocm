#!/bin/bash
# Four-arm composition benchmark (A stock, B GEMM, C VAE, D combined).
#   scripts/benchmark_abcd.sh [WIDTH HEIGHT STEPS ROUNDS OUT_TAG]
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$PKG/../../.." && pwd)"
PY="${QIR21_PYTHON:-$REPO/.venv-linux-lab/bin/python}"
W="${1:-1024}"; H="${2:-1024}"; S="${3:-24}"; R="${4:-1}"
TAG="${5:-abcd_${W}x${H}_s${S}}"
OUT="${QIR21_OUT:-/work/qir21/compose}"
if [[ ! -x "$PY" ]]; then
  echo "ERROR: python not found: $PY (set QIR21_PYTHON)" >&2
  exit 2
fi
"$PY" "$REPO/bench/qir_kernel_21/compose.py" \
  --width "$W" --height "$H" --steps "$S" --rounds "$R" --warmup 1 \
  --arms A,B,C,D --order A,B,C,D --out "$OUT" --tag "$TAG" \
  --port "${QIR21_PORT:-8420}" --save-latent
