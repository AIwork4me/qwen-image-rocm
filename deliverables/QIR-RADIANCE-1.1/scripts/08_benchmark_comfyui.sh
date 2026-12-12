#!/bin/bash
source "$(dirname "$0")/_common.sh"
# Fair A/B needs the same model, workflow, runtime and generation parameters in ComfyUI.
# This host has no ComfyUI environment: the script records that fact instead of inventing numbers.
OUT=$QIR_DELIV/evidence/W09
mkdir -p "$OUT"
say "look for an existing ComfyUI"
FOUND=$(ls -d /home/*/ComfyUI /opt/ComfyUI 2>/dev/null | head -1)
if [ -z "$FOUND" ]; then
  cat > "$OUT/comfyui_status.txt" <<EOF
status: NOT_RUN
reason: no ComfyUI installation on this host; installing one needs its own Python
        environment and the same Qwen-Image 2.1 weights (IQ8R for a strict comparison).
        Neither was present when this delivery was frozen.
evidence: this file
EOF
  cat "$OUT/comfyui_status.txt"
  exit 0
fi
say "ComfyUI found at $FOUND (baseline not executed by this script)"
cat > "$OUT/comfyui_status.txt" <<EOF
status: FOUND_NOT_BENCHMARKED
path: $FOUND
reason: the frozen workflow/model of QIR-KERNEL-2.0 was not available to this run.
EOF
cat "$OUT/comfyui_status.txt"
