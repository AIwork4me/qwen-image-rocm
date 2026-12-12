#!/usr/bin/env python3
"""Soak analysis (QAF30 surrogate gates): drift / VRAM growth / NaN."""
import json, sys
from collections import defaultdict
from pathlib import Path

recs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
rounds = defaultdict(lambda: defaultdict(list))   # (wp,cell) -> round -> p50
free, nans = [], 0
for r in recs:
    if r["rec"] == "soak_round":
        rounds[(r["wp"], r["cell"])][r["round"]] = r["p50"]
        free.append((r["ts"], r["free"]))
        nans += r["nan_inf"]
ok = True
print("| workpoint | cell | rounds | first p50 | last p50 | drift% |")
print("|---|---|---|---|---|---|")
for (wp, cell), rr in sorted(rounds.items()):
    ks = sorted(rr)
    first, last = rr[ks[0]], rr[ks[-1]]
    drift = (last - first) / first * 100
    bad = abs(drift) > 10
    ok &= not bad
    print(f"| {wp} | {cell} | {len(ks)} | {first:.3f} | {last:.3f} | {drift:+.1f}% {'FLAG' if bad else ''} |")
free_v = [f for _, f in free]
growth = free_v[0] - min(free_v)
print(f"\nrounds total={max(ks for ks in [sorted(rr) for rr in rounds.values()] for ks in ks) + 1 if rounds else 0}")
print(f"nan_total={nans} (gate: 0) -> {'PASS' if nans == 0 else 'FAIL'}")
print(f"vram growth={growth:.1f} MiB (gate: <=512) -> {'PASS' if growth <= 512 else 'FAIL'}")
print(f"drift gate <=10% -> {'PASS' if ok else 'FLAG'}")
json.dump({"nan_total": nans, "vram_growth_mib": round(growth, 1),
           "drift_ok": ok, "rounds": {f"{wp}/{c}": {str(k): v for k, v in rr.items()} for (wp, c), rr in rounds.items()}},
          open(Path(sys.argv[1]).with_name("soak_analysis.json"), "w"), indent=1)
