#!/usr/bin/env bash
# Install the QIR research node into a ComfyUI checkout. It is inert unless
# QIR_FUSE_QKV / QIR_TRACE_DIR / QIR_PROFILE_DIR is set at server launch.
# QIR-KERNEL-1.0, MIT-licensed integration code (ComfyUI itself stays GPL-3.0).
set -euo pipefail
COMFY="${1:?usage: install_qir_fusion.sh /path/to/ComfyUI}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$COMFY/custom_nodes/qir_fusion"
cp "$HERE/qir_fusion/__init__.py" "$COMFY/custom_nodes/qir_fusion/__init__.py"
echo "installed $COMFY/custom_nodes/qir_fusion/__init__.py"
echo "enable fused QKV: QIR_FUSE_QKV=1 python main.py ..."
echo "trace only:       QIR_TRACE_DIR=/tmp/qir_trace python main.py ..."
