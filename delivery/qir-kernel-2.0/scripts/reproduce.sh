#!/bin/bash
# Reproduce the QIR-2.0 exact-GEMM A/B result on a qualified W7900.
#
#   scripts/reproduce.sh [OUT_DIR]
#
# Requires: the qwen-image-rocm repository checkout (this package lives inside
# it), the ComfyUI lab venv used by bench/qir_kernel_lab, and the frozen BF16
# model files listed in 06_HARDWARE_SUPPORT_MATRIX.md.
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$PKG/../.." && pwd)"
OUT="${1:-$REPO/bench/results/qir-kernel-2.0/reproduce}"
PY="${QIR20_PYTHON:-$REPO/.venv-linux-lab/bin/python}"

if [[ ! -x "$PY" ]]; then
  echo "ERROR: python not found: $PY (set QIR20_PYTHON)" >&2
  exit 2
fi

"$PY" "$PKG/scripts/health_check.py"
mkdir -p "$OUT"

"$PY" "$PKG/benchmarks/run_ab_test.py" \
  --width 1024 --height 1024 --steps 24 --seed 42 \
  --out "$OUT/ab_1024_s24" --port "${QIR20_PORT:-8230}"

"$PY" "$PKG/benchmarks/run_ab_test.py" \
  --width 1024 --height 1024 --steps 40 --seed 42 \
  --out "$OUT/ab_1024_s40" --port "${QIR20_PORT:-8230}"

echo "[qir20] reproduce complete: $OUT"
