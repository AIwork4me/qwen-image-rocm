#!/bin/bash
# 09_generate_final_report.sh -- aggregate logs into a status report; never invents results.
source "$(dirname "$0")/_common.sh"
OUT="$QIR_LOG_DIR/final"
mkdir -p "$OUT"
REPORT="$OUT/FINAL_STATUS.md"
{
  echo "# QIR-RADIANCE-1.0 final status (generated)"
  echo
  echo "- generated: $(date -Iseconds)"
  echo "- host: $(uname -a)"
  echo "- kfd: $( [ -e /dev/kfd ] && echo present || echo ABSENT )"
  echo "- rocm: $ROCM_PATH"
  echo "- model: $MODEL_FILE"
  echo
  echo "## logs"
  for f in "$QIR_LOG_DIR"/*.log; do
    [ -f "$f" ] || continue
    echo "- $(basename "$f"): $(grep -c . "$f") lines"
  done
  echo
  echo "## gates"
  echo "| Gate | Status |"
  echo "|---|---|"
  echo "| G0 | $([ -e /dev/kfd ] || true; echo 'see 01 log') |"
  echo "| G1 | $([ -x "$RAD_BIN" ] && echo PASS || echo NOT_RUN) |"
  echo "| G2 | $([ -e /dev/kfd ] && echo 'see 05 log' || echo BLOCKED) |"
  echo "| G4/G5 | NOT_RUN unless 06/07/08 produced data |"
  echo "| G7 | $([ -e /dev/kfd ] && echo 'see 10 log' || echo NOT_RUN) |"
} > "$REPORT"
log "09 DONE: $REPORT"
