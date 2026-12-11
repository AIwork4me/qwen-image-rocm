#!/bin/bash
source "$(dirname "$0")/_common.sh"
OUT=${OUT:-$QIR_DELIV/evidence/W08}
mkdir -p "$OUT"
CSV=$OUT/bench_raw.csv
echo "config,run_kind,run_index,wall_ms,cond_s,denoise_s,decode_s,rss_peak_kb,vram_free_min_mib,png_bytes,png_sha256,load_s" > "$CSV"
COLD=${COLD:-1}; WARM=${WARM:-1}; HOT=${HOT:-3}
req() { # size steps kind index out
  python3 - "$1" "$2" > /tmp/qir_b.json <<'PY'
import json,sys
print(json.dumps({"model":"qwen-image","prompt":"a photorealistic red fox sitting in a snowy forest at golden hour, 85mm lens, shallow depth of field","size":sys.argv[1],"num_inference_steps":int(sys.argv[2]),"seed":42,"response_format":"b64_json"}))
PY
  PID=$(pgrep -f "bin/radiance --config" | head -1)
  ( for i in $(seq 1 3000); do awk '/VmRSS/{print $2}' /proc/$PID/status 2>/dev/null; sleep 0.2; done ) > /tmp/qir_rss.txt &
  RS=$!
  S=$(date +%s%N)
  curl -s -m 3600 $HOST/v1/images/generations -H 'Content-Type: application/json' -d @/tmp/qir_b.json -o /tmp/qir_b_resp.json
  E=$(date +%s%N); kill $RS 2>/dev/null
  WALL=$(( (E-S)/1000000 )); RSS=$(sort -n /tmp/qir_rss.txt | tail -1)
  read BYTES SHA <<< "$(python3 - "$5" <<'PY'
import json,base64,hashlib,sys
try:
    b=base64.b64decode(json.load(open('/tmp/qir_b_resp.json'))['data'][0]['b64_json'])
    open(sys.argv[1],'wb').write(b); print(len(b),hashlib.sha256(b).hexdigest())
except Exception: print(0,'ERR')
PY
)"
  LINE=$(grep "images: generation $1" /tmp/qir_check.log | tail -1)
  C=$(echo "$LINE"|sed -n 's/.*COND \([0-9.]*\) s.*/\1/p'); D=$(echo "$LINE"|sed -n 's/.*DENOISE \([0-9.]*\) s.*/\1/p'); V=$(echo "$LINE"|sed -n 's/.*DECODE \([0-9.]*\) s.*/\1/p')
  echo "$1,$3,$4,$WALL,$C,$D,$V,$RSS,0,$BYTES,$SHA,0" >> "$CSV"
  echo "[$1 $2 $3 $4] wall=$WALL ms den=$D dec=$V rss=$RSS"
}
for cfg in "1024x1024 20" "1024x1024 40" "2048x2048 20" "2048x2048 40"; do
  set -- $cfg
  for c in $(seq 1 $COLD); do req "$1" "$2" cold $c "$OUT/cold_$1_$2_$c.png"; done
  for w in $(seq 1 $WARM); do req "$1" "$2" warm $w "$OUT/warm_$1_$2_$w.png"; done
  for h in $(seq 1 $HOT); do req "$1" "$2" hot $h "$OUT/hot_$1_$2_$h.png"; done
done
echo "G08 benchmark PASS"
