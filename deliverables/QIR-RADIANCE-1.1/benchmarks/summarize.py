#!/usr/bin/env python3
"""Summarize the W08 raw ledger into the tables used by PERFORMANCE_REPORT.md.

The bench harness records the requested size but not the step count, so the cell is recovered
from the denoise time: 20 steps of 1024^2 take ~18 s, 40 steps ~36 s, 2048^2 20 steps ~104 s,
40 steps ~208 s. Rows are checked against those bands and an unrecognised row aborts the summary.
"""
import csv, statistics, sys, collections

p = sys.argv[1] if len(sys.argv) > 1 else "evidence/W08/bench_raw.csv"
rows = list(csv.DictReader(open(p)))

def cell(r):
    res = r["config"]
    d = float(r["denoise_s"] or 0)
    if res == "1024x1024" and 10 <= d < 28: return ("1024x1024", 20, "B01")
    if res == "1024x1024" and 28 <= d < 60: return ("1024x1024", 40, "B02")
    if res == "2048x2048" and 80 <= d < 160: return ("2048x2048", 20, "B03")
    if res == "2048x2048" and d >= 160: return ("2048x2048", 40, "B04")
    raise SystemExit("unclassified row: %r" % r)

by = collections.defaultdict(list)
for r in rows:
    by[(cell(r), r["run_kind"])].append(r)

def pct(v, q):
    v = sorted(v); n = len(v)
    if n == 1: return v[0]
    return v[min(n - 1, int(round(q * (n - 1))))]

print("| cell | res | steps | kind | n | p50 ms | p95 ms | mean ms | min | max | stdev |")
print("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
for (c, kind), rs in sorted(by.items(), key=lambda kv: (kv[0][0][2], kv[0][1])):
    v = [int(r["wall_ms"]) for r in rs]
    sd = statistics.pstdev(v) if len(v) > 1 else 0.0
    print("| %s | %s | %d | %s | %d | %d | %d | %.0f | %d | %d | %.0f |" % (
        c[2], c[0], c[1], kind, len(v), pct(v, .5), pct(v, .95), statistics.mean(v), min(v), max(v), sd))

print()
print("| cell | kind | n | cond s | denoise s | decode s | denoise ms/step | peak vram MiB | peak rss MiB | png sha (first) |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
for (c, kind), rs in sorted(by.items(), key=lambda kv: (kv[0][0][2], kv[0][1])):
    n = len(rs)
    cond = statistics.mean(float(r["cond_s"] or 0) for r in rs)
    den = statistics.mean(float(r["denoise_s"] or 0) for r in rs)
    dec = statistics.mean(float(r["decode_s"] or 0) for r in rs)
    vram = max(24536 - int(r["vram_free_min_mib"]) for r in rs if r["vram_free_min_mib"] not in ("", "0")) \
           if any(r["vram_free_min_mib"] not in ("", "0") for r in rs) else 0
    rss = max(int(r["rss_peak_kb"]) for r in rs) // 1024
    print("| %s | %s | %d | %.3f | %.3f | %.3f | %.0f | %d | %d | %s |" % (
        c[2], kind, n, cond, den, dec, den * 1000 / c[1], vram, rss, rs[0]["png_sha256"][:12]))

print()
print("Cold/warm/hot are the same model and prompt; cold includes a full model load (7.9-9.1 s).")
