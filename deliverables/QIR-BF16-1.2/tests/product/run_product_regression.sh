#!/usr/bin/env bash
# F01.4 product guard regression runner (CPU-only; GPU hidden before torch import).
set -u
D="$(cd "$(dirname "$0")/../.." && pwd)"   # deliverables/QIR-BF16-1.2
export CUDA_VISIBLE_DEVICES=""
export HIP_VISIBLE_DEVICES=""
PY=${QIR_PY:-python3}
cd "$D/tests/product" && exec $PY test_a7_guards.py
