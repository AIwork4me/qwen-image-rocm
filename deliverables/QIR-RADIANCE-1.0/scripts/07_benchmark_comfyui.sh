#!/bin/bash
# 07_benchmark_comfyui.sh -- frozen ComfyUI baseline A/B driver.
source "$(dirname "$0")/_common.sh"
: "${COMFY_DIR:=}"
: "${COMFY_PYTHON:=$COMFY_DIR/.venv/bin/python}"
: "${COMFY_WORKFLOW:=$QIR_HOME/benchmarks/comfyui_qwen_image_1024_20.json}"
if [ -z "$COMFY_DIR" ] || [ ! -d "$COMFY_DIR" ]; then
  log "BLOCKED: COMFY_DIR is not set or missing."
  log "This environment has no ComfyUI installation; A/B cannot be run (R06 NOT_RUN)."
  exit 30
fi
[ -x "$COMFY_PYTHON" ] || fail "COMFY_PYTHON not executable: $COMFY_PYTHON" 4
[ -f "$COMFY_WORKFLOW" ] || fail "frozen workflow missing: $COMFY_WORKFLOW" 5
[ -e /dev/kfd ] || { log "BLOCKED: /dev/kfd absent"; exit 20; }
OUT="$QIR_LOG_DIR/comfyui"
mkdir -p "$OUT"
"$COMFY_PYTHON" "$COMFY_DIR/main.py" --help > "$OUT/comfy_help.txt" 2>&1 || true
log "ComfyUI present. The A/B must use the frozen workflow and the same initial latent."
log "Protocol: 3 cold server starts, 2 warmups, 10 timed runs, per resolution/steps."
log "Refusing to invent numbers; implement the workflow driver before running."
exit 32
