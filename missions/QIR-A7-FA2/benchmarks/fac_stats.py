#!/usr/bin/env python3
"""QIR-A7-FA2 offline statistics (FAC15/FAC16/FAC30/FAC31).

Paired-by-process: per (wp, impl) process mean of timed samples.
ratio(base=X, cand=Y) = mean(Y)/mean(X) resampled at process level,
bootstrap B=10000 percentile CI95. For this mission the headline ratio is
FA_latency / A7_latency (A7 speedup > 1 means A7 faster), computed with
base=competitor, cand=A7 (pairs = (competitor_proc_mean, a7_proc_mean)).

Also: pre-registered practical-difference classification (±5%/10% bands,
FAC30) incl. equivalence check (CI fully inside ±5%).
"""
from __future__ import annotations
import json, math, random, statistics as st, sys
from collections import defaultdict
from pathlib import Path

B = 10000
RNG = random.Random(20261213)

def load(paths):
    recs = []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs

def bootstrap_ratio_ci(pairs):
    n = len(pairs)
    if n == 0:
        return None
    ratios = []
    for _ in range(B):
        idx = [RNG.randrange(n) for _ in range(n)]
        ratios.append(sum(pairs[i][1] for i in idx) / sum(pairs[i][0] for i in idx))
    ratios.sort()
    return ratios[int(0.025 * B)], ratios[-int(0.025 * B) - 1]

def classify(lo, hi):
    """A7-vs-competitor: ratio = competitor/A7. >1 => A7 faster."""
    if lo > 1.10:
        return "STRONG_A7_LEAD"
    if lo > 1.05:
        return "PRACTICAL_A7_LEAD"
    if lo >= 0.95 and hi <= 1.05:
        return "PRACTICALLY_EQUIVALENT"
    if hi < 0.95:
        return "PRACTICALLY_BEHIND"
    if hi < 1.05 and lo >= 0.95:
        return "PRACTICALLY_EQUIVALENT"
    return "INCONCLUSIVE"

def agg(recs, rec_type):
    samples = defaultdict(lambda: defaultdict(dict))
    for r in recs:
        if r.get("rec") != rec_type or r.get("mode", "stat") == "pilot":
            continue
        s = r.get("samples")
        if s is None:
            continue
        samples[r["wp"]][r.get("impl") or r.get("variant")][r.get("proc", 0)] = s
    out = {}
    for wp, impls in samples.items():
        out[wp] = {}
        for impl, procs in impls.items():
            pm = {p: st.fmean(s) for p, s in procs.items()}
            allx = [x for s in procs.values() for x in s]
            out[wp][impl] = {
                "proc_means": {p: round(m, 4) for p, m in sorted(pm.items())},
                "pooled": {"n": len(allx), "mean": round(st.fmean(allx), 4),
                           "p50": round(sorted(allx)[len(allx) // 2], 4),
                           "p90": round(sorted(allx)[min(len(allx) - 1, math.ceil(0.9 * len(allx)) - 1)], 4),
                           "std": round(st.pstdev(allx), 4),
                           "cv": round(st.pstdev(allx) / st.fmean(allx), 5)},
                "procs": len(pm)}
    return out

def pairwise(aggro, a, b):
    """ratio b/a per wp with CI; b faster => ratio <1. Returns dict."""
    res = {}
    for wp, impls in aggro.items():
        if a not in impls or b not in impls:
            continue
        pa, pb = impls[a]["proc_means"], impls[b]["proc_means"]
        common = sorted(set(pa) & set(pb))
        if not common:
            continue
        pairs = [(pa[p], pb[p]) for p in common]
        point = st.fmean([y for _, y in pairs]) / st.fmean([x for x, _ in pairs])
        ci = bootstrap_ratio_ci(pairs)
        res[wp] = {"point": round(point, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)],
                   "procs": len(common)}
    return res

def main():
    src = sys.argv[1:-1] if len(sys.argv) > 2 else sys.argv[1:2]
    outp = Path(sys.argv[-1] if len(sys.argv) > 2 else "fac_stats.json")
    recs = load(src)
    rep = {"operator": agg(recs, "perf"),
           "operator_kernel_only": agg(recs, "perf_kernel_only"),
           "block": agg(recs, "block_perf"),
           "attn_subgraph": agg(recs, "attn_subgraph_perf")}
    # headline: A7 speedup vs each competitor (Speedup = FA_latency / A7_latency,
    # mission definition; >1 = A7 faster). pairwise(a=denominator, b=numerator).
    comp = [c for c in ["fa02_triton_amd", "fa05_rocwmma", "fa02", "fa05"]
            if any(c in impls for impls in rep["operator"].values())]
    for a7 in ["a7_strict_T4", "a7_perf_T7"]:
        for c in comp:
            r = pairwise(rep["operator"], a7, c)
            if r:
                sec = rep.setdefault("a7_speedup", {})[f"{a7}_vs_{c}"] = r
                for wp, e in r.items():
                    e["verdict"] = classify(e["ci95"][0], e["ci95"][1])
    # geomeans over common workpoints
    for a7 in ["a7_strict_T4", "a7_perf_T7"]:
        for c in comp:
            key = f"{a7}_vs_{c}"
            if key in rep.get("a7_speedup", {}):
                pts = [e["point"] for e in rep["a7_speedup"][key].values()]
                if pts:
                    rep.setdefault("geomean", {})[key] = round(math.exp(sum(math.log(x) for x in pts) / len(pts)), 4)
    outp.write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for sec in ["operator", "operator_kernel_only"]:
        print(f"== {sec} ==")
        for wp, impls in rep.get(sec, {}).items():
            for impl, e in impls.items():
                print(f"  {wp:14s} {impl:18s} mean={e['pooled']['mean']:9.3f} p50={e['pooled']['p50']:9.3f} cv={e['pooled']['cv']:.4f} procs={e['procs']}")
    print("== A7 speedups (ratio=FA/A7, >1 => A7 faster) ==")
    for key, wps in rep.get("a7_speedup", {}).items():
        for wp, e in wps.items():
            print(f"  {key:34s} {wp:14s} {e['point']:.3f} CI95=[{e['ci95'][0]:.3f},{e['ci95'][1]:.3f}] {e['verdict']}")
    print("geomeans:", rep.get("geomean", {}))

if __name__ == "__main__":
    main()
