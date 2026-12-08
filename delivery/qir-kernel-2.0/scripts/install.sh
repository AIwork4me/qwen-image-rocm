#!/bin/bash
# QIR-KERNEL-2.0 idempotent installer (Linux only).
#
#   scripts/install.sh [COMFYUI_DIR]
#
# Copies the package to ${QIR20_INSTALL_DIR:-/opt/qir-kernel-2.0} and links the
# ComfyUI custom node.  Nothing in the ComfyUI source tree is modified; only a
# symlink under custom_nodes/ is created (previous different link is backed up).
set -euo pipefail

PKG_SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${QIR20_INSTALL_DIR:-/opt/qir-kernel-2.0}"
COMFY="${1:-${COMFYUI_DIR:-}}"
PYTHON="${QIR20_PYTHON:-python3}"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "ERROR: QIR-KERNEL-2.0 is Linux-only" >&2
  exit 2
fi

if ! "$PYTHON" - <<'PY'
import torch, sys
if not torch.cuda.is_available() or torch.version.hip is None:
    sys.exit("no HIP GPU visible in this Python")
print("torch", torch.__version__, "hip", torch.version.hip)
PY
then
  echo "ERROR: run with the product ComfyUI Python (QIR20_PYTHON=...)" >&2
  exit 3
fi

echo "[qir20] installing to $DEST"
mkdir -p "$DEST"
for d in src configs benchmarks scripts tests integrations evidence; do
  mkdir -p "$DEST/$d"
done
cp -a "$PKG_SRC/src/." "$DEST/src/"
cp -a "$PKG_SRC/configs/." "$DEST/configs/"
cp -a "$PKG_SRC/benchmarks/." "$DEST/benchmarks/"
cp -a "$PKG_SRC/scripts/." "$DEST/scripts/"
cp -a "$PKG_SRC/integrations/." "$DEST/integrations/"
cp -a "$PKG_SRC/evidence/." "$DEST/evidence/" 2>/dev/null || true

if [[ -n "$COMFY" ]]; then
  if [[ ! -d "$COMFY/custom_nodes" ]]; then
    echo "ERROR: $COMFY/custom_nodes not found" >&2
    exit 4
  fi
  LINK="$COMFY/custom_nodes/qir20_exact_gemm"
  TARGET="$DEST/integrations/comfyui/qir20_exact_gemm"
  if [[ -L "$LINK" && "$(readlink -f "$LINK")" == "$(readlink -f "$TARGET")" ]]; then
    echo "[qir20] custom node already linked: $LINK"
  else
    if [[ -e "$LINK" || -L "$LINK" ]]; then
      BACKUP="$LINK.qir20.bak.$(date +%Y%m%dT%H%M%S)"
      mv "$LINK" "$BACKUP"
      echo "[qir20] existing custom node backed up to $BACKUP"
    fi
    ln -s "$TARGET" "$LINK"
    echo "[qir20] linked $LINK -> $TARGET"
  fi
  echo "[qir20] restart ComfyUI; QIR20_EXACT_GEMM=auto is the default"
else
  echo "[qir20] COMFYUI_DIR not given; skipping custom-node link"
fi

echo "[qir20] install complete. Verify with:"
echo "  $PYTHON $DEST/scripts/health_check.py"
