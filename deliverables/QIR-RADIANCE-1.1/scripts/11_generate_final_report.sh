#!/bin/bash
source "$(dirname "$0")/_common.sh"
OUT=$QIR_DELIV/reports
say "assemble the performance table from the raw ledger"
python3 - <<'PY'
import csv, statistics, os
p='/mnt/c/Users/Rocm/Desktop/Meng/repo/deliverables/QIR-RADIANCE-1.1/evidence/W08/bench_raw.csv'
rows=list(csv.DictReader(open(p)))
by={}
for r in rows:
    key=(r['config'], r['run_kind'])
    by.setdefault(key, []).append(int(r['wall_ms']))
print('| config | kind | n | p50 ms | p95 ms | mean ms | min | max |')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for (cfg,kind),v in sorted(by.items()):
    v=sorted(v); n=len(v)
    p50=statistics.median(v); p95=v[min(n-1, int(round(0.95*(n-1))))]
    print('| %s | %s | %d | %d | %d | %.0f | %d | %d |'%(cfg,kind,n,p50,p95,statistics.mean(v),v[0],v[-1]))
PY
echo
echo "reports written under $OUT"
