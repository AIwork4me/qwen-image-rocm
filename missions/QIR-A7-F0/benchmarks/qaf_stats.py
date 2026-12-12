#!/usr/bin/env python3
"""QIR-A7-F0 offline statistics (QAF10/QAF12/QAF27).

Paired-by-process analysis: per process, per (wp, impl): mean of timed samples.
Speedup_p = mean(r0_a_p) / mean(cand_p). Bootstrap B=10000 resampling process
indices with replacement (cluster-level, honors process independence); CI95 =
percentile 2.5/97.5. Also pooled distribution stats and r0_a-vs-r0_b drift check.
"""
from __future__ import annotations
import json, math, random, statistics as st, sys
from collections import defaultdict
from pathlib import Path

B = 10000
RNG = random.Random(20261212)

def load(paths):
    recs = []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs

def bootstrap_ci(pairs, B=B):
    """pairs: list of (base_val, cand_val) per process -> speedup dist CI."""
    n = len(pairs)
    if n == 0:
        return None
    ratios = []
    for _ in range(B):
        idx = [RNG.randrange(n) for _ in range(n)]
        sb = sum(pairs[i][0] for i in idx)
        sc = sum(pairs[i][1] for i in idx)
        ratios.append(sb / sc)
    ratios.sort()
    return ratios[int(0.025 * B)], ratios[-int(0.025 * B) - 1]

def agg_perf(recs, rec_type, impl_key, base_impl="r0_a"):
    """-> {wp: {impl: {"proc_means": {proc: mean}, "pooled": {...}, "speedup": {...}}}}"""
    samples = defaultdict(lambda: defaultdict(dict))   # wp -> impl -> proc -> [ms]
    for r in recs:
        if r.get("rec") == rec_type and "samples_ms" not in r and "samples" not in r:
            continue
        if r.get("rec") != rec_type:
            continue
        if r.get("mode", "stat") == "pilot" and rec_type == "perf":
            continue  # formal stats from stat procs only (pilot excluded)
        key = r[impl_key]
        proc = r.get("proc", 0)
        s = r.get("samples") or r.get("samples_ms")
        if s is None:
            continue
        samples[r["wp"]][key][proc] = s
    out = {}
    for wp, impls in samples.items():
        out[wp] = {}
        base = impls.get(base_impl)
        for impl, procs in impls.items():
            pm = {p: st.fmean(s) for p, s in procs.items()}
            allx = [x for s in procs.values() for x in s]
            entry = {"proc_means": {p: round(m, 4) for p, m in sorted(pm.items())},
                     "pooled": {"n": len(allx), "mean": round(st.fmean(allx), 4),
                                "p50": round(sorted(allx)[len(allx) // 2], 4),
                                "cv": round(st.pstdev(allx) / st.fmean(allx), 5)}}
            if base and impl not in (base_impl, "r0_b") and set(pm) & set(p2 := {p: st.fmean(s) for p, s in base.items()}):
                common = sorted(set(pm) & set(p2))
                pairs = [(p2[p], pm[p]) for p in common]
                point = st.fmean([a for a, _ in pairs]) / st.fmean([b for _, b in pairs])
                lo, hi = bootstrap_ci(pairs)
                entry["speedup"] = {"point": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)],
                                    "procs": len(common),
                                    "latency_reduction": round(1 - 1 / point, 4)}
            out[wp][impl] = entry
        if base:
            p2 = {p: st.fmean(s) for p, s in base.items()}
            rb = impls.get("r0_b")
            if rb:
                p3 = {p: st.fmean(s) for p, s in rb.items()}
                common = sorted(set(p2) & set(p3))
                if common:
                    dr = [p2[p] / p3[p] for p in common]
                    out[wp]["_drift_r0a_over_r0b"] = {"mean": round(st.fmean(dr), 4),
                                                      "min": round(min(dr), 4), "max": round(max(dr), 4)}
    return out

def main():
    src = sys.argv[1:-1] if len(sys.argv) > 2 else sys.argv[1:2]
    outp = Path(sys.argv[-1] if len(sys.argv) > 2 else "stats.json")
    recs = load(src)
    report = {"operator": agg_perf(recs, "perf", "impl"),
              "operator_kernel_only": agg_perf(recs, "perf_kernel_only", "impl"),
              "block": agg_perf(recs, "block_perf", "variant", ),
              "attn_subgraph": agg_perf(recs, "attn_subgraph_perf", "variant")}
    # geometric means of point speedups (where present)
    for sec, cand in [("operator", "a7_strict_T4"), ("operator", "a7_perf_T7"), ("operator", "a7_v1_T0")]:
        pts = [report[sec][wp][cand]["speedup"]["point"] for wp in report[sec]
               if cand in report[sec][wp] and "speedup" in report[sec][wp][cand]]
        if pts:
            report.setdefault("geomean", {})[f"{sec}:{cand}"] = round(math.exp(sum(math.log(x) for x in pts) / len(pts)), 4)
    for sec in ["block", "attn_subgraph"]:
        for cand in ["strict", "perf"]:
            pts = [report[sec][wp][cand]["speedup"]["point"] for wp in report[sec]
                   if cand in report[sec][wp] and "speedup" in report[sec][wp][cand]]
            if pts:
                report.setdefault("geomean", {})[f"{sec}:{cand}"] = round(math.exp(sum(math.log(x) for x in pts) / len(pts)), 4)
    outp.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    # console summary
    for sec in ["operator", "block", "attn_subgraph"]:
        print(f"== {sec} ==")
        for wp, impls in report.get(sec, {}).items():
            if wp.startswith("_"):
                print("  drift", wp, impls); continue
            for impl, e in impls.items():
                sp = e.get("speedup")
                if sp:
                    print(f"  {wp:14s} {impl:16s} pooled_mean={e['pooled']['mean']:9.3f} speedup={sp['point']:.3f} CI95=[{sp['ci95'][0]:.3f},{sp['ci95'][1]:.3f}] n={e['pooled']['n']}")
    print("geomeans:", report.get("geomean", {}))

if __name__ == "__main__":
    main()
