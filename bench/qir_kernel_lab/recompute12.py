"""Independent recompute from raw QIR-1.2 records (no summary tables read)."""

from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

ROOT = Path("/opt/work/qir12")
OUT = Path("reports/qir-kernel-1.2/INDEPENDENT_RECOMPUTE_REPORT.md")


def med(xs):
    return statistics.median(xs) if xs else None


def main():
    lines = [
        "# Independent Recompute (QIR-1.2)",
        "",
        "Rebuilt from raw runner records/JSON, not from scoreboards.",
        "",
    ]
    base = {}
    for res in ("i8_1024", "i8_2048"):
        d = json.load(open(ROOT / f"artifacts/h00_baseline/{res}/record.json"))
        for arm, r in d["arms"].items():
            rounds = [x for x in r["rounds"] if x["round"] > 0]
            steps = [med(x["step_times_s"][1:]) * 1000 for x in rounds]
            base[f"{res}/{arm}"] = {
                "cached_ms": round(med(steps), 1),
                "dit_s": round(med([x["ksampler_s"] for x in rounds]), 3),
                "vae_s": round(med([x["vae_decode_s"] for x in rounds]), 3),
                "wall_s": round(med([x["wall_s"] for x in rounds]), 3),
                "peak_mb": round(max(x["vram_peak_mb"] for x in rounds), 1),
                "n": len(rounds),
            }
    lines += ["## Fresh baseline (recomputed)", "", "```", json.dumps(base, indent=1), "```", ""]
    # attention autotune
    att = []
    for f in sorted(glob.glob(str(ROOT / "artifacts/h02/bench_*.json"))):
        d = json.load(open(f))
        a = d["config"]["attend"]
        att.append(
            {
                "label": d["label"],
                "median_ms": a["median_ms"],
                "p95": a["p95_ms"],
                "tops": d["attend_effective_tops"],
                "bitwise": d.get("vs_baseline_bitwise"),
            }
        )
    lines += [
        "## Attention standalone (recomputed medians/p95)",
        "",
        "```",
        json.dumps(att, indent=1),
        "```",
        "",
    ]
    # VAE
    vae = []
    for tag in ("pareto", "conv2d_fast", "mem16_final", "fp16vae2048"):
        for f in sorted(glob.glob(str(ROOT / f"artifacts/h06/{tag}/lab/vae_*.json"))):
            d = json.load(open(f))
            vae.append(
                {
                    "tag": tag,
                    "file": Path(f).name,
                    "gpu_ms": d["decode_gpu_ms"],
                    "peak_mb": d["peak_vram_mb"],
                    "alloc_mb": round(d["torch_peak_alloc_bytes"] / 2**20, 1),
                }
            )
    lines += ["## VAE decodes (raw node records)", "", "```", json.dumps(vae, indent=1), "```", ""]
    # soak
    s = json.load(open(ROOT / "artifacts/h09_soak/soak.json"))
    rows = s["rows"]
    by = {}
    for r in rows:
        k = f"{r['w']}x{r['h']}"
        by.setdefault(k, []).append(r)
    sob = {
        k: {
            "n": len(v),
            "wall_med_s": round(med([x["wall_s"] for x in v]), 2),
            "peak_max_mb": round(max(x["device_peak_mb"] for x in v), 1),
            "vae_ms_med": round(med([x.get("vae_ms") for x in v if x.get("vae_ms")]), 1),
        }
        for k, v in by.items()
    }
    lines += [
        "## Soak (recomputed per shape)",
        "",
        "```",
        json.dumps(sob, indent=1),
        "```",
        "",
        f"Failures: {s['summary']['failures']} / {s['summary']['images']} images.",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print("RECOMPUTE_DONE", OUT)


if __name__ == "__main__":
    main()
