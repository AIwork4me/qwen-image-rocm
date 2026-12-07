"""Recompute scoreboards from raw run records (independent of SUMMARY.json)."""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
from pathlib import Path


def load_runs(results_root, run_id_prefix):
    rows = []
    for d in sorted(glob.glob(str(Path(results_root) / (run_id_prefix + "*")))):
        for f in sorted(glob.glob(str(Path(d) / "*.json"))):
            r = json.load(open(f))
            if r.get("run_kind") not in ("measure", None):
                continue
            if r.get("run_kind") is None:
                continue
            run = r["runs"][0]
            rows.append({
                "run_id": Path(d).name,
                "experiment": r.get("experiment"),
                "prompt": r.get("prompt_id"),
                "seed": r.get("seed"),
                "total_s": run["total_s"],
                "ksampler_s": r.get("ksampler_s"),
                "execution_s": r.get("execution_time_s") or run.get("denoise_s"),
                "vae_s": run.get("vae_decode_s"),
                "te_s": run.get("text_encode_s"),
                "step_median_s": r.get("steady_step_median_s"),
                "step_times_s": run.get("step_times_s"),
                "vram_peak_mb": r.get("vram_peak_mb"),
                "vram_device_peak_mb": r.get("vram_device_peak_mb"),
                "image_sha256": r.get("image_sha256"),
                "attention": r.get("attention_evidence"),
            })
    return rows


def stats(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return {}
    vals.sort()
    n = len(vals)
    med = statistics.median(vals)
    mean = statistics.fmean(vals)
    sd = statistics.pstdev(vals) if n > 1 else 0.0
    p95 = vals[min(n - 1, math.ceil(0.95 * n) - 1)]
    return {"n": n, "median": round(med, 4), "mean": round(mean, 4),
            "p95": round(p95, 4), "min": round(vals[0], 4), "max": round(vals[-1], 4),
            "cv_pct": round(100 * sd / mean, 3) if mean else None}


def summarize(rows):
    out = {"n": len(rows)}
    for k in ("total_s", "ksampler_s", "execution_s", "vae_s", "te_s",
              "step_median_s", "vram_peak_mb", "vram_device_peak_mb"):
        out[k] = stats([r[k] for r in rows])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="bench/results/linux-w7900")
    ap.add_argument("--run-id", action="append", required=True,
                    help="run-id prefix (repeatable)")
    ap.add_argument("--out", default="")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    allout = {}
    for rid in args.run_id:
        rows = load_runs(args.results_root, rid)
        s = summarize(rows)
        s["run_id"] = rid
        s["experiment"] = rows[0]["experiment"] if rows else None
        allout[rid] = s
        if not args.json:
            print(f"== {rid} ({s['experiment']}) n={s['n']}")
            for k in ("total_s", "ksampler_s", "execution_s", "vae_s",
                      "step_median_s", "vram_peak_mb", "vram_device_peak_mb"):
                v = s[k]
                if v:
                    print(f"   {k:20s} med={v['median']:9.3f} p95={v['p95']:9.3f} "
                          f"cv={v['cv_pct']}% min={v['min']} max={v['max']}")
    if args.out:
        Path(args.out).write_text(json.dumps(allout, indent=2))
    if args.json:
        print(json.dumps(allout, indent=2))


if __name__ == "__main__":
    main()
