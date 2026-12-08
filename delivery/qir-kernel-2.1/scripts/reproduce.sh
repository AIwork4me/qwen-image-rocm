#!/bin/bash
# Reproduce QIR-KERNEL-2.1 on a qualified W7900 Linux host.
#   scripts/reproduce.sh [stock|gemm|vae|combined|numerical|guard|perf|memory|all]
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$PKG/../../.." && pwd)"
PY="${QIR21_PYTHON:-$REPO/.venv-linux-lab/bin/python}"
COMFY="${QIR21_COMFYUI_DIR:-${QIR21_COMFY:-}}"
MODE="${1:-all}"
OUT="${QIR21_OUT:-/work/qir21/reproduce}"
export QIR21_COMFYUI_DIR="${COMFY:-$QIR21_COMFYUI_DIR}"
mkdir -p "$OUT"

case "$MODE" in
  stock)
    "$PY" "$REPO/bench/qir_kernel_21/compose.py" --width 1024 --height 1024 --steps 24 \
      --rounds 1 --warmup 1 --arms A --order A --out "$OUT" --tag stock_1024_s24 --save-latent
    ;;
  gemm)
    "$PY" "$REPO/bench/qir_kernel_21/compose.py" --width 1024 --height 1024 --steps 24 \
      --rounds 1 --warmup 1 --arms B --order B --out "$OUT" --tag gemm_1024_s24 --save-latent
    ;;
  vae)
    "$PY" "$REPO/bench/qir_kernel_21/compose.py" --width 1024 --height 1024 --steps 24 \
      --rounds 1 --warmup 1 --arms C --order C --out "$OUT" --tag vae_1024_s24 --save-latent
    ;;
  combined)
    "$PY" "$REPO/bench/qir_kernel_21/compose.py" --width 1024 --height 1024 --steps 24 \
      --rounds 1 --warmup 1 --arms D --order D --out "$OUT" --tag combined_1024_s24 --save-latent
    ;;
  numerical)
    "$PY" "$REPO/bench/qir_kernel_21/operator_verify.py" --reference "$OUT/operator_ref.json" \
      --out "$OUT/operator_verify.json"
    "$PY" "$REPO/bench/qir_kernel_21/vae_compare.py" \
      --latent "$OUT/stock_1024_s24/baseline/latent_baseline_r0.pt" --out "$OUT/vae_compare"
    ;;
  guard)
    "$PY" "$PKG/scripts/health_check.py" --out "$OUT/health_check.json"
    "$PY" "$REPO/bench/qir_kernel_21/fault_injection.py" --out "$OUT/q21_faults"
    ;;
  perf)
    bash "$PKG/scripts/benchmark_abcd.sh" 1024 1024 24 2 "repro_1024_s24"
    ;;
  memory)
    "$PY" "$REPO/bench/qir_kernel_21/memory_pareto.py" --out "$OUT/memory"
    ;;
  all)
    "$PY" "$PKG/scripts/health_check.py" --out "$OUT/health_check.json"
    bash "$PKG/scripts/benchmark_abcd.sh" 1024 1024 24 1 "repro_abcd_1024_s24"
    bash "$PKG/scripts/benchmark_abcd.sh" 1024 1024 40 1 "repro_abcd_1024_s40"
    ;;
  *)
    echo "unknown mode $MODE" >&2; exit 2;;
esac
echo "[qir21] reproduce $MODE complete: $OUT"
