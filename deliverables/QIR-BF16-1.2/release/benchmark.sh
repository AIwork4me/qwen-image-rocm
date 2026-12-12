#!/usr/bin/env bash
# PT04 — 组件基准（--component attention/a7_v2；F0 A/B 走 native_linux_benchmark.sh f0ab）
set -u
case "${1:-}" in
  --component) COMP=${2:-}; shift 2 ;;
  *) COMP=${1:-attention/a7_v2} ;;
esac
case "$COMP" in
  attention/a7_v2|a7_v2)
    DIR="$(cd "$(dirname "$0")/../product/attention/a7_v2" && pwd)"
    exec ${QIR_PY:-python3} "$DIR/benchmark.py" "$@" ;;
  *) echo "unknown component: $COMP"; exit 1 ;;
esac
