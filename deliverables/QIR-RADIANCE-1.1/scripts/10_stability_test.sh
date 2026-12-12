#!/bin/bash
source "$(dirname "$0")/_common.sh"
OUT=${OUT:-$QIR_DELIV/evidence/W11}
mkdir -p "$OUT"
N=${N:-10}
SIZE=${SIZE:-1024x1024}
FAIL=0
PID=$(pgrep -f "bin/radiance --config" | head -1)
echo "run,wall_ms,rss_kb,vram_free_mib,bytes,sha" > "$OUT/stability.csv"
for i in $(seq 1 $N); do
  RSS0=$(awk '/VmRSS/{print $2}' /proc/$PID/status)
  S=$(date +%s%N)
  curl -s -m 1800 $HOST/v1/images/generations -H 'Content-Type: application/json' \
    -d "{\"model\":\"qwen-image\",\"prompt\":\"a still life of fruit on a table, soft window light, photo\",\"size\":\"$SIZE\",\"num_inference_steps\":20,\"seed\":$((1000+i)),\"response_format\":\"b64_json\"}" \
    -o /tmp/qir_s.json
  E=$(date +%s%N)
  BYTES=$(python3 - <<'PY'
import json,base64
try:
    print(len(base64.b64decode(json.load(open('/tmp/qir_s.json'))['data'][0]['b64_json'])))
except Exception: print(0)
PY
)
  [ "$BYTES" -gt 1000 ] || FAIL=$((FAIL+1))
  RSS=$(awk '/VmRSS/{print $2}' /proc/$PID/status)
  V=$(HSA_ENABLE_DXG_DETECTION=1 "$QIR_WORK/w01/free_vram" 2>/dev/null | sed -n 's/.*free \([0-9]*\) MiB.*/\1/p')
  echo "$i,$(( (E-S)/1000000 )),$RSS,$V,$BYTES,0" >> "$OUT/stability.csv"
  echo "run $i: ${BYTES} B, wall $(( (E-S)/1000000 )) ms, rss $RSS kB, vram_free $V MiB"
done
echo "failures: $FAIL / $N"
echo "G11 stability: $((N-FAIL))/$N"
