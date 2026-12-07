#!/usr/bin/env bash
# Build the gfx1100 research GEMM and install this opt-in node. Inert unless
# QIR_GEMM11=1 is set at ComfyUI launch.
set -euo pipefail
COMFY="${1:?usage: install.sh /path/to/ComfyUI}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
SRC="$ROOT/kernels/rdna3/qir_gemm.hip"
HIPCC="${HIPCC:-/opt/rocm/bin/hipcc}"
mkdir -p "$COMFY/custom_nodes/qir_gemm11"
"$HIPCC" -O3 -std=c++17 --offload-arch=gfx1100 -shared -fPIC \
  -o "$COMFY/custom_nodes/qir_gemm11/libqirgemm.so" "$SRC" \
  -Wno-unused-function -Wno-unused-result
cp "$HERE/__init__.py" "$COMFY/custom_nodes/qir_gemm11/__init__.py"
echo "installed $COMFY/custom_nodes/qir_gemm11 (enable with QIR_GEMM11=1)"
