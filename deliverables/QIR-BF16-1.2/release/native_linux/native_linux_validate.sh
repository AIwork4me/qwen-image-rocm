#!/usr/bin/env bash
# PT05/N01 — 内核数值与尾块验证（独立 Kernel 层）
set -u
DIR="$(cd "$(dirname "$0")/../../product/attention/a7_v2" && pwd)"
PY=${QIR_PY:-python3}
echo "== A7 v2 Native Linux validate =="
cd "$DIR" && $PY validate.py "$@"
