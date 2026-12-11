#!/bin/bash
# 06_benchmark_radiance.sh -- frozen B05-B08 (IQ8R). FP8 is UNSUPPORTED on 2.9.0.
source "$(dirname "$0")/_common.sh"
[ -x "$RAD_BIN" ] || fail "radiance not built (run 02)" 4
[ -s "$MODEL_FILE" ] || fail "model missing (run 03)" 5
[ -e /dev/kfd ] || { log "BLOCKED: /dev/kfd absent; no engine-level benchmark possible"; exit 20; }
: "${RUN_ID:=$(date +%Y%m%d-%H%M%S)}"
OUT="$QIR_LOG_DIR/bench-$RUN_ID"
[ -e "$OUT" ] && fail "refusing to overwrite $OUT" 24
mkdir -p "$OUT"
cat > "$OUT/plan.csv" <<'CSV'
id,width,height,steps,model
B05,1024,1024,20,IQ8R
B06,1024,1024,40,IQ8R
B07,2048,2048,20,IQ8R
B08,2048,2048,40,IQ8R
CSV
CONFIG="$OUT/radiance.yaml"
cat > "$CONFIG" <<YAML
server:
  host: 127.0.0.1
  port: 8000
  log: info
models:
  qwen-image:
    model: $MODEL_FILE
    tp: 1
YAML
"$RAD_BIN" --config "$CONFIG" > "$OUT/server.log" 2>&1 &
PID=$!; trap 'kill $PID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && break; sleep 2; done
printf 'id,width,height,steps,run,wall_s,http_code\n' > "$OUT/benchmark_raw.csv"
tail -n +2 "$OUT/plan.csv" | while IFS=, read -r id w h steps model; do
  for run in 1 2 3; do
    start=$(date +%s.%N)
    code=$(curl -s -o "$OUT/${id}_${run}.json" -w '%{http_code}' \
      http://127.0.0.1:8000/v1/images/generations -H 'Content-Type: application/json' \
      -d "{\"model\":\"qwen-image\",\"prompt\":\"a lighthouse at dusk, oil painting\",\"size\":\"${w}x${h}\",\"num_inference_steps\":${steps},\"seed\":42}")
    end=$(date +%s.%N)
    echo "$id,$w,$h,$steps,$run,$(echo "$end-$start"|bc),$code" | tee -a "$OUT/benchmark_raw.csv"
  done
done
log "06 DONE (raw: $OUT/benchmark_raw.csv); 2 warmups + 10 hot runs per config still required"
