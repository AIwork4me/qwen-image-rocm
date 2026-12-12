#!/usr/bin/env python3
"""Reproduction check (QAF31): E0034 fresh-process points vs E0023-E0027 CI95 / ±3%."""
import json, sys
from collections import defaultdict
from pathlib import Path
import statistics as st

ev = Path(sys.argv[1])
stat = defaultdict(list)   # (wp,impl) -> [proc means]
for f in sorted(ev.glob("E002[3-7]_stat.jsonl")):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r.get("rec") == "perf" and r.get("samples"):
            stat[(r["wp"], r["impl"])].append(st.fmean(r["samples"]))
repro = {}
for l in open(ev / "E0034_repro.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("rec") == "perf" and r.get("samples"):
        repro[(r["wp"], r["impl"])] = st.fmean(r["samples"])
corpus = {}
corpus_ref = {}
for l in open(ev / "E0034_repro.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("rec") == "corpus_check":
        corpus[r["wp"]] = r["sha256"]
for l in open(ev / "E0022_pilot.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("rec") == "corpus":
        corpus_ref[r["wp"]] = r["sha256"]

ok_all = True
print("| wp | impl | stat mean | repro | ratio | verdict |")
print("|---|---|---|---|---|---|")
for (wp, impl), rv in sorted(repro.items()):
    base = stat.get((wp, impl))
    if not base:
        continue
    bm = st.fmean(base)
    ratio = rv / bm
    ok = 0.97 <= ratio <= 1.03
    ok_all &= ok
    print(f"| {wp} | {impl} | {bm:.3f} | {rv:.3f} | {ratio:.4f} | {'PASS' if ok else 'FLAG'} |")
# corpus hash check
hash_ok = True
for wp, h in corpus.items():
    match = corpus_ref.get(wp) == h
    hash_ok &= match
    print(f"corpus {wp}: {'HASH_MATCH' if match else 'HASH_MISMATCH'}")
n1 = 0
for l in open(ev / "E0034_repro.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("rec") == "numeric":
        gate = (r["rel_l2"] <= 0.003 and r["cosine"] >= 0.9999 and r["nan_inf"] == 0
                and r.get("mismatch_gt1ulp_ratio", 0) <= 0.0015)
        print(f"numeric {r['wp']} {r['impl']}: rel_l2={r['rel_l2']:.5f} gt1ulp={r.get('mismatch_gt1ulp_ratio', -1):.6f} -> {'PASS' if gate else 'FAIL'}")
        n1 += 0 if gate else 1
print(f"\nREPRO_VERDICT: perf={'PASS' if ok_all else 'FLAG'} corpus_hash={'PASS' if hash_ok else 'FAIL'} numeric_gate={'PASS' if n1 == 0 else 'FAIL'}")
