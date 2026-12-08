#!/bin/bash
# QIR-KERNEL-2.1 idempotent installer (Linux only).
#   scripts/install.sh [COMFYUI_DIR]
# Installs the package and links the custom node. Installation does NOT enable
# either optimization; enable with QIR21_EXACT_GEMM / QIR21_VAE_CONV2D.
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${QIR21_INSTALL_DIR:-/opt/qir-kernel-2.1}"
COMFY="${1:-${QIR21_COMFYUI_DIR:-}}"
PYTHON="${QIR21_PYTHON:-python3}"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "ERROR: QIR-KERNEL-2.1 is Linux-only" >&2
  exit 2
fi
if ! "$PYTHON" - <<'PY'
import sys, torch
if not torch.cuda.is_available() or torch.version.hip is None:
    sys.exit("no HIP GPU visible")
print("torch", torch.__version__, "hip", torch.version.hip)
PY
then
  echo "ERROR: run with the product ComfyUI Python (QIR21_PYTHON=...)" >&2
  exit 3
fi

if [[ -f "$PKG/ARTIFACT_MANIFEST.json" ]]; then
  "$PYTHON" - "$PKG" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
man = json.loads((root / "ARTIFACT_MANIFEST.json").read_text())
bad = []
for rel, want in man.get("sha256", {}).items():
    p = root / rel
    if not p.exists():
        bad.append(f"missing {rel}")
        continue
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != want:
        bad.append(f"hash {rel}")
if bad:
    raise SystemExit("manifest verification failed: " + ", ".join(bad[:8]))
print("manifest verified", len(man.get("sha256", {})), "files")
PY
fi

echo "[qir21] installing to $DEST"
mkdir -p "$DEST"
for d in src configs scripts integrations tests benchmarks evidence; do
  mkdir -p "$DEST/$d"
done
cp -a "$PKG/src/." "$DEST/src/"
cp -a "$PKG/configs/." "$DEST/configs/"
cp -a "$PKG/scripts/." "$DEST/scripts/"
cp -a "$PKG/integrations/." "$DEST/integrations/"
cp -a "$PKG/tests/." "$DEST/tests/"
cp -a "$PKG/benchmarks/." "$DEST/benchmarks/" 2>/dev/null || true
cp -a "$PKG/evidence/." "$DEST/evidence/" 2>/dev/null || true

if [[ -n "$COMFY" ]]; then
  if [[ ! -d "$COMFY/custom_nodes" ]]; then
    echo "ERROR: $COMFY/custom_nodes not found" >&2
    exit 4
  fi
  LINK="$COMFY/custom_nodes/qir21_dispatch"
  TARGET="$DEST/integrations/comfyui/qir21_dispatch"
  if [[ -L "$LINK" && "$(readlink -f "$LINK")" == "$(readlink -f "$TARGET")" ]]; then
    echo "[qir21] custom node already linked: $LINK"
  else
    if [[ -e "$LINK" || -L "$LINK" ]]; then
      BACKUP="$LINK.qir21.bak.$(date +%Y%m%dT%H%M%S)"
      mv "$LINK" "$BACKUP"
      echo "[qir21] existing custom node backed up to $BACKUP"
    fi
    ln -s "$TARGET" "$LINK"
    echo "[qir21] linked $LINK -> $TARGET"
  fi
  if grep -q "input.squeeze(2)" "$COMFY/comfy/ops.py" 2>/dev/null; then
    echo "[qir21] note: ComfyUI already has a native single-frame Conv2D path;"
    echo "         the adapter will refuse to double-specialize VAE convs."
  fi
  echo "[qir21] installation is inert: set QIR21_EXACT_GEMM=on and/or QIR21_VAE_CONV2D=on"
else
  echo "[qir21] COMFYUI_DIR not given; package installed without custom-node link"
fi

echo "[qir21] verify:"
echo "  $PYTHON $DEST/scripts/health_check.py --out /tmp/qir21_health.json"
