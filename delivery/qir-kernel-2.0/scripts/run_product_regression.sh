#!/bin/bash
# Product regression after enabling QIR-2.0: health, 1024/24-40 A/B, pixel gate,
# and a bounded mixed queue. Does not modify product source.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$DIR/../.." && pwd)"
OUT="${1:-$REPO/bench/results/qir-kernel-2.0/product_regression}"
PY="${QIR20_PYTHON:-$REPO/.venv-linux-lab/bin/python}"
mkdir -p "$OUT"
"$PY" "$DIR/health_check.py" | tee "$OUT/health_check.txt"
"$PY" "$DIR/../benchmarks/run_ab_test.py" --width 1024 --height 1024 --steps 24 \
  --seed 42 --out "$OUT/ab_1024_s24" --port "${QIR20_PORT:-8250}"
"$PY" "$DIR/../benchmarks/run_ab_test.py" --width 1024 --height 1024 --steps 40 \
  --seed 42 --out "$OUT/ab_1024_s40" --port "${QIR20_PORT:-8250}"
"$PY" "$DIR/../benchmarks/mixed_queue_soak.py" --requests 10 --out "$OUT/soak10" \
  --port "${QIR20_PORT:-8250}"
echo "[qir20] product regression complete: $OUT"
