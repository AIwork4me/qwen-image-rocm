#!/usr/bin/env python3
"""Aggregate QIR-2.0 A/B run records into CSV/JSON scoreboards.

Input: directories produced by the lab runner, each containing record_base.json
and record_exact.json plus PNGs.  Pixel equality is computed on decoded RGB
arrays, never on PNG file hashes (PNG metadata can differ while pixels do not).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from PIL import Image


def _pixels(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _find_png(d: Path, label: str, round_idx: int) -> Path | None:
    for pat in (f"{label}_r{round_idx}.png", f"{label}_round{round_idx}.png"):
        p = d / pat
        if p.exists():
            return p
    return None


def _metrics(a: Path, b: Path) -> dict:
    A, B = _pixels(a), _pixels(b)
    exact = bool(np.array_equal(A, B))
    diff = np.abs(A.astype(np.int16) - B.astype(np.int16))
    mse = float(np.mean((A.astype(np.float64) - B.astype(np.float64)) ** 2))
    psnr = float("inf") if mse == 0 else float(10.0 * np.log10(255.0**2 / mse))
    return {
        "pixel_exact": exact,
        "max_abs_255": int(diff.max()),
        "mae_255": float(diff.mean()),
        "psnr_db": psnr,
    }


def collect(run_dir: Path, resolution: str, steps: int, seed: int) -> list[dict]:
    rows = []
    base_rec = json.loads((run_dir / "record_base.json").read_text())
    exact_rec = json.loads((run_dir / "record_exact.json").read_text())
    base_round = base_rec["rounds"][-1]
    exact_round = exact_rec["rounds"][-1]
    base_png = _find_png(run_dir, "base", base_round["round"])
    exact_png = _find_png(run_dir, "exact", exact_round["round"])
    m = _metrics(base_png, exact_png) if base_png and exact_png else {}
    for arm, rec in (("baseline", base_round), ("exact", exact_round)):
        step_ms = [x * 1000.0 for x in rec.get("step_times_s", []) if x > 0.01]
        rows.append(
            {
                "resolution": resolution,
                "steps": steps,
                "seed": seed,
                "arm": arm,
                "ksampler_s": rec.get("ksampler_s"),
                "vae_decode_s": rec.get("vae_decode_s"),
                "wall_s": rec.get("wall_s"),
                "step_median_ms": round(statistics.median(step_ms), 3) if step_ms else None,
                "vram_peak_mb": rec.get("vram_peak_mb"),
                "image_sha256": rec.get("image_sha256"),
                "pixel_exact_vs_baseline": m.get("pixel_exact"),
                "max_abs_255": m.get("max_abs_255"),
                "mae_255": m.get("mae_255"),
                "psnr_db": m.get("psnr_db"),
            }
        )
    b, e = rows[0], rows[1]
    if b["ksampler_s"] and e["ksampler_s"]:
        b["dit_step_reduction_pct"] = round(100.0 * (1.0 - e["ksampler_s"] / b["ksampler_s"]), 3)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="triples RUN_DIR=RESOLUTION:STEPS:SEED (e.g. dir=1024x1024:24:42)",
    )
    ap.add_argument("--csv", default="evidence/PERFORMANCE_SCOREBOARD.csv")
    a = ap.parse_args()
    all_rows = []
    for spec in a.runs:
        path, meta = spec.split("=", 1)
        res, steps, seed = meta.split(":")
        rows = collect(Path(path), res, int(steps), int(seed))
        if rows[0].get("dit_step_reduction_pct") is not None and rows[1]["ksampler_s"]:
            # reduction applies to the shared config row (write to exact row too)
            rows[1]["dit_step_reduction_pct"] = rows[0]["dit_step_reduction_pct"]
        all_rows.extend(rows)
    out = Path(a.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"wrote {out} ({len(all_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
