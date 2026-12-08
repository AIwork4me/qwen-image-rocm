#!/usr/bin/env python3
"""Pivot ATTENTION_MICROBENCH.jsonl into a layout scoreboard CSV."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="evidence/ATTENTION_MICROBENCH.jsonl")
    ap.add_argument("--csv", default="evidence/LAYOUT_SCOREBOARD.csv")
    a = ap.parse_args()
    rows = [json.loads(x) for x in Path(a.jsonl).read_text().splitlines() if x.strip()]
    table: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        if r.get("measurement_status") != "GPU_EVENT":
            continue
        key = (r["case"], r["backend"])
        table[key][r["arm"]] = r
    out = []
    for (case, backend), arms in sorted(table.items()):
        l0 = arms.get("baseline_BNHD_strided")
        l2 = arms.get("contiguous_KV_only")
        l3 = arms.get("contiguous_BHND")
        if not l0:
            continue
        out.append(
            {
                "case": case,
                "q_length": l0.get("q_length"),
                "kv_length": l0.get("kv_length"),
                "backend": backend,
                "L0_median_ms": l0.get("median_ms"),
                "L2_median_ms": l2.get("median_ms") if l2 else None,
                "L3_median_ms": l3.get("median_ms") if l3 else None,
                "L2_reduction_pct": round(100 * (1 - l2["median_ms"] / l0["median_ms"]), 3)
                if l2 and l0.get("median_ms")
                else None,
                "L3_reduction_pct": round(100 * (1 - l3["median_ms"] / l0["median_ms"]), 3)
                if l3 and l0.get("median_ms")
                else None,
            }
        )
    p = Path(a.csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {p} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
