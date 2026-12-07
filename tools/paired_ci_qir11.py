#!/usr/bin/env python3
"""Compute paired DiT CIs from the 3-seed AB/BA records."""
import json
import random
import statistics as st
from pathlib import Path

B=Path(__file__).resolve().parents[1]/'bench/results/qir-kernel-1.1'

def vals(tag, arm):
    p=B/'ab'/tag/'record.json'
    if not p.exists():
        return []
    r=json.loads(p.read_text())
    return [
        x['ksampler_s'] for x in r['arms'][arm]['rounds']
        if x.get('ksampler_s') and x.get('round', 0) > 0
    ]

def ci(diffs):
    if not diffs:
        return None
    random.seed(0)
    boot=[]
    for _ in range(5000):
        boot.append(st.mean([random.choice(diffs) for _ in diffs]))
    boot.sort()
    return {'n':len(diffs),'diffs':[round(d,4) for d in diffs],'mean':round(st.mean(diffs),4),
            'ci95':[round(boot[125],4),round(boot[4874],4)],'pct_of_7.4':round(100*st.mean(diffs)/7.4,2)}

out={}
for res, tags in [
    ('1024', ['i8_1024_fused3_base_fusedqkv_gemm', 'i8_1024_fused3_fusedqkv_gemm_base']),
    ('2048', ['i8_2048_fused3_base_fusedqkv_gemm']),
]:
    diffs=[]
    for tag in tags:
        b=vals(tag,'base')
        c=vals(tag,'fusedqkv_gemm')
        diffs += [x-y for x,y in zip(b,c)]
    out[res]=ci(diffs)
out['note']='Positive = candidate faster. 1024 tags run in AB and BA order; 2048 AB only.'
out['existing_4pair_1024']=json.loads((B/'PAIRED_BOOTSTRAP.json').read_text())
(B/'PAIRED_BOOTSTRAP_3SEED.json').write_text(json.dumps(out,indent=1))
print(json.dumps(out,indent=1))
