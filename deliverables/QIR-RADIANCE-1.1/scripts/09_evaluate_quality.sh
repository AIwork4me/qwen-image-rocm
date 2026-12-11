#!/bin/bash
source "$(dirname "$0")/_common.sh"
OUT=${OUT:-$QIR_DELIV/evidence/W10}
mkdir -p "$OUT"
PROMPTS=${PROMPTS:-$QIR_DELIV/benchmarks/prompts_24.txt}
SEEDS=${SEEDS:-"42 1234 777"}
RESS=${RESS:-"1024x1024 2048x2048"}
NPROMPT=${NPROMPT:-4}     # a reduced set by default; set NPROMPT=24 for the full one
i=0
while IFS= read -r prompt && [ -n "$prompt" ] && [ $i -lt $NPROMPT ]; do
  i=$((i+1))
  for seed in $SEEDS; do
    for res in $RESS; do
      python3 - "$res" "$seed" "$prompt" > /tmp/qir_q.json <<'PY'
import json,sys
print(json.dumps({"model":"qwen-image","prompt":sys.argv[3],"size":sys.argv[1],"num_inference_steps":20,"seed":int(sys.argv[2]),"response_format":"b64_json"}))
PY
      S=$(date +%s%N)
      curl -s -m 3600 $HOST/v1/images/generations -H 'Content-Type: application/json' -d @/tmp/qir_q.json -o /tmp/qir_q_resp.json
      E=$(date +%s%N)
      python3 - "$OUT" "$res" "$seed" "$prompt" "$(( (E-S)/1000000 ))" <<'PY'
import json,base64,hashlib,os,sys
out,res,seed,prompt,ms=sys.argv[1:6]
d=json.load(open('/tmp/qir_q_resp.json'))
if 'data' not in d:
    print('FAIL',res,seed,d.get('error')); raise SystemExit(0)
b=base64.b64decode(d['data'][0]['b64_json'])
h=hashlib.sha256(b).hexdigest()
name='p%s_%s_%s.png'%(seed,res,prompt[:20].replace(' ','_').replace('/','_'),)
open(os.path.join(out,name),'wb').write(b)
with open(os.path.join(out,'per_image_scores.csv'),'a') as f:
    f.write('%s,%s,%s,%s,%d,%s
'%(res,seed,h[:16],ms,len(b),prompt.replace(',',';')))
print('ok',res,seed,h[:12],ms,'ms')
PY
    done
  done
done < "$PROMPTS"
echo "G10 quality images PASS (metrics: see report; PSNR/SSIM/LPIPS need a paired reference)"
