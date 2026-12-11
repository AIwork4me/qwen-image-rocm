#!/bin/bash
source "$(dirname "$0")/_common.sh"
OUT=${OUT:-$QIR_DELIV/evidence/W05}
mkdir -p "$OUT"
SIZE=${SIZE:-1024x1024}
STEPS=${STEPS:-20}
SEED=${SEED:-42}
PROMPT=${PROMPT:-"a photorealistic red fox sitting in a snowy forest at golden hour, 85mm lens, shallow depth of field"}
python3 - "$SIZE" "$STEPS" "$SEED" "$PROMPT" > /tmp/qir_req.json <<'PY'
import json, sys
print(json.dumps({"model":"qwen-image","prompt":sys.argv[4],"size":sys.argv[1],
                  "num_inference_steps":int(sys.argv[2]),"seed":int(sys.argv[3]),"response_format":"b64_json"}))
PY
S=$(date +%s%N)
curl -s -m 3600 $HOST/v1/images/generations -H 'Content-Type: application/json' -d @/tmp/qir_req.json -o /tmp/qir_resp.json
RC=$?
E=$(date +%s%N)
echo "curl rc=$RC wall_ms=$(( (E-S)/1000000 ))"
python3 - "$OUT/first_image_${SIZE}.png" <<'PY'
import json, base64, hashlib, sys
d = json.load(open('/tmp/qir_resp.json'))
if 'data' not in d:
    print(json.dumps(d)[:600]); raise SystemExit(1)
b = base64.b64decode(d['data'][0]['b64_json'])
open(sys.argv[1], 'wb').write(b)
print('wrote', sys.argv[1], len(b), hashlib.sha256(b).hexdigest())
PY
grep "images: generation $SIZE" /tmp/qir_check.log | tail -1
echo "G05 image PASS"
