#!/bin/bash
# QIR-KERNEL-2.1 rollback. Removes the custom-node link (restoring a backup if
# present) and never touches user caches or other custom nodes.
set -euo pipefail

DEST="${QIR21_INSTALL_DIR:-/opt/qir-kernel-2.1}"
COMFY="${1:-${QIR21_COMFYUI_DIR:-}}"

if [[ -n "$COMFY" ]]; then
  LINK="$COMFY/custom_nodes/qir21_dispatch"
  if [[ -L "$LINK" ]]; then
    rm "$LINK"
    echo "[qir21] removed $LINK"
  fi
  BACKUP="$(ls -1dt "$COMFY"/custom_nodes/qir21_dispatch.qir21.bak.* 2>/dev/null | head -1 || true)"
  if [[ -n "$BACKUP" ]]; then
    mv "$BACKUP" "$LINK"
    echo "[qir21] restored previous custom node from $BACKUP"
  fi
  echo "[qir21] ComfyUI source tree was never modified; restart the worker"
  echo "         to guarantee a pristine TunableOp process state."
else
  echo "[qir21] COMFYUI_DIR not given; only package copy handled"
fi

if [[ -n "${QIR21_WORKER_PIDFILE:-}" && -f "${QIR21_WORKER_PIDFILE:-}" ]]; then
  PID="$(cat "$QIR21_WORKER_PIDFILE")"
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID"
    echo "[qir21] stopped owned worker pid=$PID"
  fi
  rm -f "$QIR21_WORKER_PIDFILE"
fi

if [[ "${QIR21_PURGE:-0}" == "1" ]]; then
  rm -rf "$DEST"
  echo "[qir21] purged $DEST"
else
  echo "[qir21] package kept at $DEST (QIR21_PURGE=1 deletes it)"
fi
