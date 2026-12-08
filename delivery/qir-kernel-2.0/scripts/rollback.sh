#!/bin/bash
# QIR-KERNEL-2.0 one-command rollback.
#
#   scripts/rollback.sh [COMFYUI_DIR]
#
# Removes the qir20_exact_gemm custom-node link (restoring the most recent
# .qir20.bak if present).  Set QIR20_PURGE=1 to also delete the installed
# package copy.
set -euo pipefail

DEST="${QIR20_INSTALL_DIR:-/opt/qir-kernel-2.0}"
COMFY="${1:-${COMFYUI_DIR:-}}"

if [[ -n "$COMFY" ]]; then
  LINK="$COMFY/custom_nodes/qir20_exact_gemm"
  if [[ -L "$LINK" ]]; then
    rm "$LINK"
    echo "[qir20] removed $LINK"
  fi
  BACKUP="$(ls -1dt "$COMFY"/custom_nodes/qir20_exact_gemm.qir20.bak.* 2>/dev/null | head -1 || true)"
  if [[ -n "$BACKUP" ]]; then
    mv "$BACKUP" "$LINK"
    echo "[qir20] restored previous custom node from $BACKUP"
  fi
else
  echo "[qir20] COMFYUI_DIR not given; only package copy handled"
fi

if [[ "${QIR20_PURGE:-0}" == "1" ]]; then
  rm -rf "$DEST"
  echo "[qir20] purged $DEST"
else
  echo "[qir20] package kept at $DEST (set QIR20_PURGE=1 to delete)"
fi

echo "[qir20] rollback complete; restart ComfyUI to return to the stock GEMM path"
