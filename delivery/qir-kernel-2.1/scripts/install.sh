#!/bin/bash
# QIR-KERNEL-2.1 idempotent installer (Linux only).
#   scripts/install.sh [COMFYUI_DIR]
# Installs the package and links the custom node. Installation does NOT enable
# either optimization; enable with QIR21_EXACT_GEMM / QIR21_VAE_CONV2D.
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${QIR21_INSTALL_DIR:-/opt/qir-kernel-2.1}"
PYTHON="${QIR21_PYTHON:-python3}"
CPU_ONLY="${QIR21_CPU_ONLY:-0}"
if [[ "${1:-}" == "--cpu-only" ]]; then CPU_ONLY=1; shift; fi
COMFY="${1:-${QIR21_COMFYUI_DIR:-}}"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "ERROR: QIR-KERNEL-2.1 is Linux-only" >&2
  exit 2
fi
if [[ "$CPU_ONLY" != "1" ]]; then
  if ! "$PYTHON" - <<'PY'
import sys, torch
if not torch.cuda.is_available() or torch.version.hip is None:
    sys.exit("no HIP GPU visible")
print("torch", torch.__version__, "hip", torch.version.hip)
PY
  then
    echo "ERROR: run with the product ComfyUI Python (QIR21_PYTHON=...)." >&2
    echo "       For package-only installation without a GPU set QIR21_CPU_ONLY=1;" >&2
    echo "       that mode makes no GPU qualification claim." >&2
    exit 3
  fi
else
  echo "[qir21] CPU_ONLY_INSTALL_NO_GPU_CLAIM: package copy only"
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
if [[ -d "$DEST" && -f "$DEST/ARTIFACT_MANIFEST.json" ]]; then
  BACKUP="$DEST/.qir21_backup.$(date +%Y%m%dT%H%M%S)"
  mkdir -p "$BACKUP"
  "$PYTHON" - "$DEST" "$BACKUP" "$PKG" <<'PY'
import json, shutil, sys
from pathlib import Path
dest, backup, pkg = map(Path, sys.argv[1:])
man = json.loads((pkg / "ARTIFACT_MANIFEST.json").read_text())
for rel in man.get("sha256", {}):
    src = dest / rel
    if src.exists():
        dst = backup / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
print("backed up", len(man.get("sha256", {})), "managed files")
PY
  echo "[qir21] previous managed files backed up to $BACKUP"
fi
for d in src configs scripts integrations tests benchmarks evidence patches; do
  mkdir -p "$DEST/$d"
done
for f in "$PKG"/*.md "$PKG"/*.json "$PKG"/*.csv; do
  [[ -e "$f" ]] && cp -R "$f" "$DEST/"
done
cp -R "$PKG/src/." "$DEST/src/"
cp -R "$PKG/configs/." "$DEST/configs/"
cp -R "$PKG/scripts/." "$DEST/scripts/"
cp -R "$PKG/integrations/." "$DEST/integrations/"
cp -R "$PKG/patches/." "$DEST/patches/" 2>/dev/null || true
cp -R "$PKG/tests/." "$DEST/tests/"
cp -R "$PKG/benchmarks/." "$DEST/benchmarks/" 2>/dev/null || true
cp -R "$PKG/evidence/." "$DEST/evidence/" 2>/dev/null || true

if [[ -n "$COMFY" ]]; then
  if [[ ! -d "$COMFY/custom_nodes" ]]; then
    echo "ERROR: $COMFY/custom_nodes not found" >&2
    exit 4
  fi
  LEGACY=()
  while IFS= read -r cand; do
    [[ -n "$cand" ]] && LEGACY+=("$cand")
  done < <(find "$COMFY/custom_nodes" -maxdepth 2 -type d -name 'qir20_exact_gemm' -print 2>/dev/null)
  if [[ ${#LEGACY[@]} -gt 0 ]]; then
    echo "ERROR: legacy QIR-KERNEL-2.0 custom node detected:" >&2
    printf '  %s\n' "${LEGACY[@]}" >&2
    echo "QIR2.0 may auto-activate TunableOp at import (QIR20_EXACT_GEMM=auto)." >&2
    echo "Remove or rename the 2.0 node, or set QIR21_ALLOW_LEGACY_COEXIST=1 explicitly." >&2
    echo "Migration: LEGACY_VERSION_MIGRATION_GUIDE_CN.md" >&2
    if [[ "${QIR21_ALLOW_LEGACY_COEXIST:-0}" != "1" ]]; then
      exit 6
    fi
  fi
  if [[ "${QIR20_EXACT_GEMM:-off}" != "off" && "${QIR20_EXACT_GEMM:-off}" != "0" ]]; then
    echo "ERROR: QIR20_EXACT_GEMM=${QIR20_EXACT_GEMM} is set; unset it before installing 2.1" >&2
    exit 6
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
