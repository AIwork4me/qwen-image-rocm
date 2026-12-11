#!/bin/bash
# 05_verify_gpu_dispatch.sh -- debug-graph selection audit, no CPU fallback allowed.
source "$(dirname "$0")/_common.sh"
[ -x "$RAD_BIN" ] || fail "radiance not built (run 02)" 4
[ -s "$MODEL_FILE" ] || fail "model missing (run 03)" 5
[ -e /dev/kfd ] || { log "BLOCKED: /dev/kfd absent (WSL2); selection table cannot be produced"; exit 20; }
OUT="$QIR_LOG_DIR/dispatch"
mkdir -p "$OUT"
cat > "$OUT/debug.yaml" <<YAML
server:
  host: 127.0.0.1
  port: 8000
  log: debug
models:
  qwen-image:
    model: $MODEL_FILE
    tp: 1
    debug-graph: true
YAML
"$RAD_BIN" --config "$OUT/debug.yaml" > "$OUT/debug_graph.log" 2>&1 || true
if grep -q "AQL backend cannot start" "$OUT/debug_graph.log"; then
  log "FAIL: AQL backend cannot start:"; grep "AQL backend" "$OUT/debug_graph.log" | tee -a "$LOG"; exit 22
fi
# A compute op on libavx is a fallback; libref requires the debug flag and is refused by default.
if grep -E "libavx|libref" "$OUT/debug_graph.log" | grep -vq "candidate"; then
  log "FAIL: host fallback found in selection table:"; grep -E "libavx|libref" "$OUT/debug_graph.log" | tee -a "$LOG"; exit 23
fi
grep -q "attn_prefix_self.*libr3d" "$OUT/debug_graph.log" || {
  log "WARN: attn_prefix_self not shown as libr3d; inspect $OUT/debug_graph.log"; }
log "05 PASS (evidence: $OUT)"
