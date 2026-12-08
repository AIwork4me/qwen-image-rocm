#!/usr/bin/env python3
"""Summarize a baseline/exact run directory (step p50/p95, pipeline, cold/warm)."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
from PIL import Image


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = Path(a.run_dir)
    out = {"run_dir": str(d), "arms": {}}
    png = {}
    for arm in ("base", "exact"):
        rec_path = d / f"record_{arm}.json"
        if not rec_path.exists():
            continue
        rec = json.loads(rec_path.read_text())
        warm = rec["rounds"][-1]
        cold = rec["rounds"][0]
        steps = [x * 1000.0 for x in warm.get("step_times_s", []) if x > 0.1]
        pipeline = (warm.get("ksampler_s") or 0) + (warm.get("vae_decode_s") or 0)
        out["arms"][arm] = {
            "server_boot_s": rec.get("server_boot_s"),
            "cold_first_request_s": cold.get("wall_s"),
            "warm_request_s": warm.get("wall_s"),
            "dit_s": warm.get("ksampler_s"),
            "vae_s": warm.get("vae_decode_s"),
            "gpu_pipeline_s": pipeline,
            "steps_n": len(steps),
            "step_p50_ms": pct(steps, 0.50),
            "step_p95_ms": pct(steps, 0.95),
            "step_mean_ms": statistics.fmean(steps) if steps else None,
            "step_min_ms": min(steps) if steps else None,
            "step_max_ms": max(steps) if steps else None,
            "vram_peak_mb": warm.get("vram_peak_mb"),
            "image_sha256_file": warm.get("image_sha256"),
        }
        img = d / f"{arm}_r{warm['round']}.png"
        if img.exists():
            png[arm] = img
    if len(png) == 2:
        A = np.asarray(Image.open(png["base"]).convert("RGB"), dtype=np.uint8)
        B = np.asarray(Image.open(png["exact"]).convert("RGB"), dtype=np.uint8)
        out["pixel_exact"] = bool(np.array_equal(A, B))
        out["pixel_max_abs"] = int(np.abs(A.astype(np.int16) - B.astype(np.int16)).max())
    b = out["arms"].get("base")
    e = out["arms"].get("exact")
    if b and e:
        out["dit_reduction_pct"] = round(100 * (1 - e["dit_s"] / b["dit_s"]), 3)
        out["pipeline_reduction_pct"] = round(
            100 * (1 - e["gpu_pipeline_s"] / b["gpu_pipeline_s"]), 3
        )
        out["e2e_reduction_pct"] = round(100 * (1 - e["warm_request_s"] / b["warm_request_s"]), 3)
    text = json.dumps(out, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
