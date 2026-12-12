#!/usr/bin/env python3
"""QIR-A7-F0 report generator: aggregates evidence -> statistics/QAF_STATS.json + markdown tables.

Usage: python qaf_report.py <evidence_dir> <out_dir>
Reads E0023-E0027 stat jsonls + E0028-E0032 block jsonls + E0022 pilot + E0033-E0035.
"""
from __future__ import annotations
import json, math, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qaf_stats import load, agg_perf, bootstrap_ci
import statistics as st

WPS = ["BDU1024", "UPL1920", "BDAportrait", "RLG2752"]
RES = {"BDU1024": "1024x1024", "UPL1920": "1920x1088", "BDAportrait": "1536x2048*", "RLG2752": "2752x1536"}

def proc_means(recs, rec_type, impl_key):
    samples = defaultdict(lambda: defaultdict(dict))
    for r in recs:
        if r.get("rec") == rec_type and r.get("samples"):
            samples[r["wp"]][r[impl_key]][r.get("proc", 0)] = r["samples"]
    out = {}
    for wp, impls in samples.items():
        out[wp] = {i: {p: st.fmean(s) for p, s in procs.items()} for i, procs in impls.items()}
    return out

def paired(op_means, wp, cand, base="r0_a"):
    d_c, d_b = op_means.get(wp, {}).get(cand, {}), op_means.get(wp, {}).get(base, {})
    common = sorted(set(d_c) & set(d_b))
    return [(d_b[p], d_c[p]) for p in common]

def sp_ci(pairs):
    if not pairs:
        return None
    point = st.fmean([a for a, _ in pairs]) / st.fmean([b for _, b in pairs])
    lo, hi = bootstrap_ci(pairs)
    return point, lo, hi, len(pairs)

def main():
    ev = Path(sys.argv[1])
    outdir = Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    stat_files = sorted(ev.glob("E002[3-7]_stat.jsonl"))
    block_files = sorted(ev.glob("E00[23][0-9]_block.jsonl"))
    recs_stat = load(stat_files)
    recs_block = load(block_files) if block_files else []
    recs_pilot = load([ev / "E0022_pilot.jsonl"]) if (ev / "E0022_pilot.jsonl").exists() else []
    extra = []
    for pat in ["E0033_soak.jsonl", "E0034_repro.jsonl", "E0035_regression.jsonl"]:
        if (ev / pat).exists():
            extra += load([ev / pat])

    op = proc_means(recs_stat, "perf", "impl")
    opk = proc_means(recs_stat, "perf_kernel_only", "impl")
    blk = proc_means(recs_block, "block_perf", "variant")
    sub = proc_means(recs_block, "attn_subgraph_perf", "variant")

    R = {"operator": {}, "kernel_only": {}, "block": {}, "attn_subgraph": {}, "amdahl": {}}
    lines_b = ["| Resolution | Q x KV | R0 ms | A7v1 ms | STRICT ms | PERF ms | STRICT/R0 [CI95] | PERF/R0 [CI95] | n |",
               "|---|---|---|---|---|---|---|---|---|"]
    lines_c = ["| Resolution | R0 ms | STRICT ms | PERF ms | STRICT/R0 [CI95] | PERF/R0 [CI95] | attn share(R0) |",
               "|---|---|---|---|---|---|---|"]
    for wp in WPS:
        d = op.get(wp, {})
        def m(impl):
            xs = [v for p in d.get(impl, {}) for v in [d[impl][p]]]
            return st.fmean(xs) if xs else float("nan")
        row = {"r0": m("r0_a"), "r0_b": m("r0_b"), "v1": m("a7_v1_T0"),
               "strict": m("a7_strict_T4"), "perf": m("a7_perf_T7")}
        for cand in ["a7_v1_T0", "a7_strict_T4", "a7_perf_T7"]:
            s = sp_ci(paired(op, wp, cand))
            if s:
                row[cand + "_speedup"] = {"point": round(s[0], 4), "ci95": [round(s[1], 4), round(s[2], 4)], "procs": s[3]}
        R["operator"][wp] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
        s_st = row.get("a7_strict_T4_speedup"); s_pf = row.get("a7_perf_T7_speedup")
        qkv = ""
        for r in recs_stat:
            if r.get("rec") == "perf" and r.get("wp") == wp and "Q" in r:
                qkv = f"{r['Q']}x{r['KV']}"; break
        lines_b.append(f"| {RES[wp]} | {qkv} | {row['r0']:.2f} | {row['v1']:.2f} | {row['strict']:.2f} | {row['perf']:.2f} | "
                       f"{fmt_sp(s_st)} | {fmt_sp(s_pf)} | {s_st['procs'] if s_st else 0} |")
        # block
        db = blk.get(wp, {})
        if db:
            def mb(v):
                xs = list(db.get(v, {}).values())
                return st.fmean(xs) if xs else float("nan")
            brow = {"r0": mb("r0"), "strict": mb("strict"), "perf": mb("perf")}
            dsub = sub.get(wp, {})
            share = None
            if dsub.get("r0") and db.get("r0"):
                share = st.fmean(list(dsub["r0"].values())) / st.fmean(list(db["r0"].values()))
            for cand in ["strict", "perf"]:
                d_c, d_b2 = db.get(cand, {}), db.get("r0", {})
                common = sorted(set(d_c) & set(d_b2))
                pairs = [(d_b2[p], d_c[p]) for p in common]
                s = sp_ci(pairs)
                if s:
                    brow[cand + "_speedup"] = {"point": round(s[0], 4), "ci95": [round(s[1], 4), round(s[2], 4)], "procs": s[3]}
            R["block"][wp] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in brow.items()}
            s_st = brow.get("strict_speedup"); s_pf = brow.get("perf_speedup")
            lines_c.append(f"| {RES[wp]} | {brow['r0']:.2f} | {brow['strict']:.2f} | {brow['perf']:.2f} | "
                           f"{fmt_sp(s_st)} | {fmt_sp(s_pf)} | {share:.3f} |" if share else
                           f"| {RES[wp]} | {brow['r0']:.2f} | {brow['strict']:.2f} | {brow['perf']:.2f} | {fmt_sp(s_st)} | {fmt_sp(s_pf)} | n/a |")
            # Amdahl (block-level only; full-step/E2E = DERIVED_NOT_MEASURED)
            # k = attention-SUBGRAPH speedup (separately timed, h1 precomputed),
            # s = R0 subgraph share of R0 block. Approximate: subgraph timing boundary
            # excludes the first modnorm, so partition is not exact (disclosed).
            sub_sp = None
            if dsub.get("strict") and db.get("r0"):
                dcs, dbs = dsub["strict"], db["r0"]
                common2 = sorted(set(dcs) & set(dbs))
                if common2:
                    sub_sp = st.fmean([dbs[p] for p in common2]) / st.fmean([dcs[p] for p in common2])
            if share and sub_sp and s_st:
                s = share; k = sub_sp
                bound = 1 / ((1 - s) + s / k)
                R["amdahl"][wp] = {"attn_share_r0": round(s, 4), "attn_subgraph_speedup": round(k, 4),
                                   "block_bound_theoretical": round(bound, 4),
                                   "block_measured": round(s_st["point"], 4),
                                   "note": "approximate partition (subgraph excludes first modnorm); full-DiT-step/E2E NOT measured on this host (death domain)"}
    # kernel-only table
    for wp in WPS:
        d = opk.get(wp, {})
        if d:
            R["kernel_only"][wp] = {i: round(st.fmean(list(pp.values())), 4) for i, pp in d.items()}
    # geomeans
    gm = {}
    for sec, cands in [("operator", ["a7_v1_T0", "a7_strict_T4", "a7_perf_T7"]), ("block", ["strict", "perf"])]:
        src = R["operator"] if sec == "operator" else R["block"]
        key = {("operator", "a7_v1_T0"): "a7_v1_T0_speedup", ("operator", "a7_strict_T4"): "a7_strict_T4_speedup",
               ("operator", "a7_perf_T7"): "a7_perf_T7_speedup", ("block", "strict"): "strict_speedup",
               ("block", "perf"): "perf_speedup"}
        for c in cands:
            pts = [src[wp][key[(sec, c)]]["point"] for wp in WPS if wp in src and key[(sec, c)] in src[wp]]
            if pts:
                gm[f"{sec}:{c}"] = round(math.exp(sum(math.log(x) for x in pts) / len(pts)), 4)
    R["geomean"] = gm

    (outdir / "QAF_STATS.json").write_text(json.dumps(R, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # PERFORMANCE_COMPARISON.csv (delivery): operator + block, all backends, CI95
    csv = ["section,resolution,workpoint,QxKV,backend,p50_ms_mean_over_procs,speedup_vs_r0,ci95_low,ci95_high,procs,note"]
    for wp in WPS:
        d = R["operator"].get(wp, {})
        qkv = next((f"{r['Q']}x{r['KV']}" for r in recs_stat
                    if r.get("rec") == "perf" and r.get("wp") == wp and "Q" in r), "")
        for impl, lat in [("F0", None), ("R0_public_subquad", d.get("r0")), ("A7_v1_T0", d.get("v1")),
                          ("A7_STRICT_T4", d.get("strict")), ("A7_PERF_T7", d.get("perf"))]:
            if impl == "F0":
                csv.append(f"operator,{RES[wp]},{wp},{qkv},F0,,,,,,BLOCKED_BY_ASSET_ACCESS-not-measured")
                continue
            if lat is None:
                continue
            sp = d.get({"R0_public_subquad": None, "A7_v1_T0": "a7_v1_T0_speedup",
                        "A7_STRICT_T4": "a7_strict_T4_speedup", "A7_PERF_T7": "a7_perf_T7_speedup"}[impl])
            if sp:
                csv.append(f"operator,{RES[wp]},{wp},{qkv},{impl},{lat},{sp['point']},{sp['ci95'][0]},{sp['ci95'][1]},{sp['procs']},vs_R0_proxy_NOT_F0")
            else:
                csv.append(f"operator,{RES[wp]},{wp},{qkv},{impl},{lat},,,,,baseline")
        db = R["block"].get(wp, {})
        csv.append(f"block,{RES[wp]},{wp},{qkv},F0,,,,,,BLOCKED_BY_ASSET_ACCESS-not-measured")
        for impl, lat in [("R0_public_subquad", db.get("r0")), ("A7_STRICT_T4", db.get("strict")), ("A7_PERF_T7", db.get("perf"))]:
            if lat is None:
                continue
            spk = {"R0_public_subquad": None, "A7_STRICT_T4": "strict_speedup", "A7_PERF_T7": "perf_speedup"}[impl]
            sp = db.get(spk)
            if sp:
                csv.append(f"block,{RES[wp]},{wp},{qkv},{impl},{lat},{sp['point']},{sp['ci95'][0]},{sp['ci95'][1]},{sp['procs']},vs_R0_proxy_NOT_F0")
            else:
                csv.append(f"block,{RES[wp]},{wp},{qkv},{impl},{lat},,,,,baseline")
    csv.append("e2e,ALL,ALL,ALL,F0,,,,,,BLOCKED_BY_HOST_HARDNESS")
    csv.append("e2e,ALL,ALL,ALL,A7_STRICT_T4,,,,,,BLOCKED_BY_HOST_HARDNESS")
    csv.append("e2e,ALL,ALL,ALL,A7_PERF_T7,,,,,,BLOCKED_BY_HOST_HARDNESS")
    (outdir / "PERFORMANCE_COMPARISON.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    md = ["# QAF 统计汇总（自动生成，逐值可溯 raw_results/*.jsonl）", "",
          "## Report B — 算子级（operator latency，产品布局进出，5 进程 x 30 iter，配对 bootstrap CI95）", *lines_b, "",
          "## Report C — 真实 block-0 块级（5 进程 x 30 iter）", *lines_c, "",
          f"几何均值：{json.dumps(gm, ensure_ascii=False)}", "",
          "## Amdahl（块内实测）", json.dumps(R["amdahl"], indent=1, ensure_ascii=False), "",
          "## 全部加速比均为 vs R0 公开代理（NOT F0）；F0 对照 BLOCKED_BY_ASSET_ACCESS；E2E BLOCKED_BY_HOST_HARDNESS"]
    (outdir / "TABLES.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

def fmt_sp(s):
    if not s:
        return "n/a"
    return f"{s['point']:.3f} [{s['ci95'][0]:.3f},{s['ci95'][1]:.3f}]"

if __name__ == "__main__":
    main()
