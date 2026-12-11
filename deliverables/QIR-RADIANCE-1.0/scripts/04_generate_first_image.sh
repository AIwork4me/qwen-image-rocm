#!/bin/bash
# 04_generate_first_image.sh -- 1024x1024, 20 steps, frozen seed.
source "$(dirname "$0")/_common.sh"
[ -x "$RAD_BIN" ] || fail "radiance not built (run 02)" 4
[ -s "$MODEL_FILE" ] || fail "model missing (run 03)" 5
if [ ! -e /dev/kfd ]; then
  log "BLOCKED: /dev/kfd is absent. Radiance's AQL backend requires KFD;"
  log "         WSL2 exposes /dev/dxg only. This is the R03 blocker, not a script bug."
  exit 20
fi
OUT="$QIR_LOG_DIR/first_image"
mkdir -p "$OUT"
CONFIG="$OUT/radiance.yaml"
cat > "$CONFIG" <<YAML
server:
  host: 127.0.0.1
  port: 8000
  log: debug
models:
  qwen-image:
    model: $MODEL_FILE
    tp: 1
YAML
"$RAD_BIN" --config "$CONFIG" > "$OUT/server.log" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && break
  sleep 2
done
curl -sf http://127.0.0.1:8000/v1/models > "$OUT/models.json" || {
  tail -40 "$OUT/server.log" | tee -a "$LOG"; fail "server did not become ready" 21; }
START=$(date +%s.%N)
curl -s http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image","prompt":"a lighthouse at dusk, oil painting","size":"1024x1024","num_inference_steps":20,"seed":42,"response_format":"b64_json"}' \
  -o "$OUT/response.json"
END=$(date +%s.%N)
echo "wall_seconds=$(echo "$END-$START" | bc)" | tee -a "$LOG"
python3 - "$OUT" <<'PY'
import base64, json, sys, pathlib
out=pathlib.Path(sys.argv[1])
r=json.loads((out/"response.json").read_text())
for i,d in enumerate(r.get("data",[])):
    if "b64_json" in d:
        (out/f"image_{i}.png").write_bytes(base64.b64decode(d["b64_json"]))
print("images:", len(list(out.glob("image_*.png"))))
PY
log "04 DONE (evidence: $OUT)"
