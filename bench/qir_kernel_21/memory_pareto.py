"""Build the BF16 performance-memory Pareto table from real records."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

COMPOSE = Path("/work/qir21/compose")
VAE = Path("/work/qir21/vae")
OUT_DEFAULT = Path("/work/qwen-image-rocm/bench/results/qir-kernel-2.1/q27_memory")


def read_records():
    rows = []
    for d in sorted(COMPOSE.glob("C*")):
        rec = d / "records.jsonl"
        if not rec.exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        for line in rec.read_text().splitlines():
            r = json.loads(line)
            if r.get("phase") != "timed":
                continue
            r["resolution"] = f"{meta['args']['width']}x{meta['args']['height']}"
            r["steps"] = meta["args"]["steps"]
            rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_records()
    lines = []
    seen = set()
    for r in rows:
        arm = r["arm"].split("_r")[0]
        key = (r["resolution"], r["steps"], arm)
        if key in seen:
            continue
        seen.add(key)
        peak = r.get("vram_sampled_peak_bytes")
        torch_peak = (r.get("torch_peak") or {}).get("torch_peak_allocated_bytes")
        lines.append(
            {
                "resolution": r["resolution"],
                "steps": r["steps"],
                "arm": arm,
                "wall_s": r.get("wall_s"),
                "diT_s": r.get("ksampler_s"),
                "vae_s": r.get("vae_decode_s"),
                "sampled_peak_bytes": peak,
                "sampled_peak_GiB": round(peak / 2**30, 3) if peak else None,
                "torch_peak_alloc_bytes": torch_peak,
                "torch_peak_alloc_GiB": round(torch_peak / 2**30, 3) if torch_peak else None,
                "fits_24GiB_by_sampled_peak": bool(peak and peak < 24 * 2**30),
                "measurement": "SAMPLED_OBSERVED_PEAK_20MS" if peak else "NOT_ESTABLISHED",
            }
        )
    # VAE microbench (if present)
    for p in sorted(VAE.glob("*/VAE_FLOAT_OUTPUT_COMPARISON.json")):
        v = json.loads(p.read_text())
        lines.append(
            {
                "resolution": str(v.get("latent_shape")),
                "steps": 0,
                "arm": "vae_conv2d_microbench",
                "wall_s": round(v["conv2d_median_ms"] / 1000, 4),
                "diT_s": None,
                "vae_s": round(v["conv2d_median_ms"] / 1000, 4),
                "sampled_peak_bytes": v.get("conv2d_vram_sampled_peak_bytes"),
                "sampled_peak_GiB": round(v["conv2d_vram_sampled_peak_bytes"] / 2**30, 3)
                if v.get("conv2d_vram_sampled_peak_bytes")
                else None,
                "torch_peak_alloc_bytes": v.get("conv2d_peak_alloc_bytes"),
                "torch_peak_alloc_GiB": round(v["conv2d_peak_alloc_bytes"] / 2**30, 3)
                if v.get("conv2d_peak_alloc_bytes")
                else None,
                "fits_24GiB_by_sampled_peak": bool(
                    v.get("conv2d_vram_sampled_peak_bytes")
                    and v["conv2d_vram_sampled_peak_bytes"] < 24 * 2**30
                ),
                "measurement": "SAMPLED_OBSERVED_PEAK_20MS",
            }
        )
    if lines:
        with open(out / "BF16_MEMORY_PARETO_FRONTIER.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lines[0]))
            w.writeheader()
            w.writerows(lines)
    summary = {
        "measurement": "20ms sysfs sampling; SAMPLED_OBSERVED_PEAK, not hardware exact peak",
        "w7900_physical_gib": 47.98,
        "rx7900xtx_24gib_status": "TARGET_HARDWARE_PENDING",
        "highest_resolution_peak": lines,
        "notes": [
            "BF16 model weights are 14 GiB; no INT8 numbers are reused here.",
            "A W7900 peak above 24 GiB does not fit an RX 7900 XTX 24GB",
            "until a numerically validated memory strategy is physically qualified.",
        ],
    }
    (out / "MEMORY_SUMMARY.json").write_text(json.dumps(summary, indent=1))
    print("MEMORY_PARETO_ROWS", len(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
