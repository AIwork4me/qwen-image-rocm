#!/usr/bin/env bash
# PT04 — 组件验证（--component attention/a7_v2）
set -u
case "${1:-}" in
  --component) COMP=${2:-}; shift 2 ;;
  *) COMP=${1:-attention/a7_v2} ;;
esac
case "$COMP" in
  attention/a7_v2|a7_v2)
    DIR="$(cd "$(dirname "$0")/../product/attention/a7_v2" && pwd)"
    exec ${QIR_PY:-python3} "$DIR/validate.py" "$@" ;;
  gemm)
    echo "gemm 组件: 使用 product/tuning_database/ + PYTORCH_TUNABLEOP_ENABLED=1（S04 交付）" ;;
  *) echo "unknown component: $COMP (available: attention/a7_v2, gemm)"; exit 1 ;;
esac
