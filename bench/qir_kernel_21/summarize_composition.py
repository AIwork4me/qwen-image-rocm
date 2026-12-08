"""Summarize Q24 A/B/C/D raw records into scoreboards and verdicts."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = Path("/work/qir21/compose")
OUT = REPO / "bench" / "results" / "qir-kernel-2.1" / "q24_composition"
LATENTS = {
    "baseline": "latent_baseline_r{r}.pt",
    "gemm_only": "latent_gemm_only_r{r}.pt",
    "vae_only": "latent_vae_only_r{r}.pt",
    "combined": "latent_combined_r{r}.pt",
}
ARMS = ["baseline", "gemm_only", "vae_only", "combined"]


def median(xs):
    return statistics.median(xs) if xs else None


def p95(xs):
    if not xs:
        return None
    s = sorted(xs)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return s[idx]


def load_runs():
    runs = {}
    for d in sorted(SRC.glob("C*")):
        if not d.is_dir() or "C07c" in d.name:
            continue
        rec_path = d / "records.jsonl"
        if not rec_path.exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        rows = [json.loads(line) for line in rec_path.read_text().splitlines() if line]
        runs[d.name] = {"meta": meta, "rows": rows}
    return runs


def arm_stats(rows):
    timed = [r for r in rows if r.get("phase") == "timed"]
    walls = [r["wall_s"] for r in timed]
    ks = [r["ksampler_s"] for r in timed if r.get("ksampler_s") is not None]
    vae = [r["vae_decode_s"] for r in timed if r.get("vae_decode_s") is not None]
    peaks = [r["vram_sampled_peak_bytes"] for r in timed if r.get("vram_sampled_peak_bytes")]
    tpeaks = [r["torch_peak"]["torch_peak_allocated_bytes"] for r in timed if r.get("torch_peak")]
    steps = [r.get("step_times_s") or [] for r in timed]
    first = [s[0] for s in steps if s]
    steady = [statistics.median(s[1:]) for s in steps if len(s) > 1]
    return {
        "n": len(timed),
        "wall_median_s": round(median(walls), 4) if walls else None,
        "wall_samples_s": walls,
        "ksampler_median_s": round(median(ks), 4) if ks else None,
        "vae_median_s": round(median(vae), 4) if vae else None,
        "peak_sampled_bytes": max(peaks) if peaks else None,
        "peak_torch_alloc_bytes": max(tpeaks) if tpeaks else None,
        "first_step_median_s": round(median(first), 4) if first else None,
        "steady_step_median_s": round(median(steady), 4) if steady else None,
        "wall_cv": round(statistics.pstdev(walls) / statistics.mean(walls), 4)
        if len(walls) > 1 and statistics.mean(walls)
        else None,
        "wall_p95_s": round(p95(walls), 4) if walls else None,
    }


def num_status(runs):
    out = []
    for tag, run in runs.items():
        if "C07b" in tag:
            continue
        rows = run["rows"]
        keyed = {}
        for r in rows:
            if r.get("phase") != "timed":
                continue
            canonical = r["arm"].split("_r")[0]
            keyed.setdefault(r["round"], {})[canonical] = r
        for rnd, arms in sorted(keyed.items()):
            base = arms.get("baseline")
            if not base:
                continue
            entry = {
                "resolution": tag,
                "round": rnd,
                "seed": base["seed"],
                "pixel_sha256": {a: arms[a].get("pixel_sha256") for a in arms},
                "pixel_exact": {
                    a: arms[a].get("pixel_sha256") == base.get("pixel_sha256") for a in arms
                },
                "png_sha256": {a: arms[a].get("image_sha256") for a in arms},
            }
            lat = run["meta"]["args"].get("save_latent")
            if lat:
                d = SRC / tag
                hashes = {}
                for arm, pat in LATENTS.items():
                    p = d / arm / pat.format(r=rnd)
                    if p.exists():
                        import torch

                        blob = torch.load(p, map_location="cpu", weights_only=False)
                        t = blob["samples"]
                        hashes[arm] = hashlib.sha256(
                            t.contiguous().view(torch.uint8).numpy().tobytes()
                        ).hexdigest()
                    else:
                        hashes[arm] = None
                entry["latent_sha256"] = hashes
                entry["latent_exact"] = {
                    a: hashes.get(a) is not None and hashes.get(a) == hashes.get("baseline")
                    for a in hashes
                }
            out.append(entry)
    return out


def merge_clean_baseline(matrix):
    """Replace the CPU-contended C07 A arm with the clean C07b A arm."""
    clean = next((r for r in matrix if r["tag"].startswith("C07b")), None)
    main = next(
        (r for r in matrix if r["tag"].startswith("C07-") and r["resolution"] == "2048x2048"),
        None,
    )
    if not (clean and main and clean["A_wall_s"]):
        return matrix
    note = main.get("A_baseline_note")
    for key in (
        "A_wall_s",
        "A_ksampler_s",
        "A_vae_s",
        "A_peak_mb",
        "A_torch_peak_alloc_mb",
        "A_wall_cv",
        "A_first_step_s",
        "A_steady_step_s",
    ):
        main[key] = clean.get(key)
    main["A_baseline_note"] = (
        "C07 measured A is order/allocator-sensitive (C07 A, C07b A, C07c A all slower "
        "than factorial estimate); B/C/D are pixel-identical; report both measured and "
        "factorial baseline"
    )
    if note:
        main["A_baseline_note"] += f" ({note})"
    A, B, C, D = main["A_wall_s"], main.get("B_wall_s"), main.get("C_wall_s"), main.get("D_wall_s")
    if all((A, B, C, D)):
        main["A_measured_s"] = A
        main["A_factorial_s"] = round(B + C - D, 4)
        main["combined_reduction_pct_measured"] = round(100 * (A - D) / A, 3)
        main["combined_reduction_pct_factorial"] = round(100 * (B + C - D - D) / (B + C - D), 3)
        main["performance_basis"] = "MEASURED_A_ORDER_SENSITIVE_FACTORIAL_REPORTED"
        main["gemm_saving_s"] = round(A - B, 4)
        main["vae_saving_s"] = round(A - C, 4)
        main["combined_saving_s"] = round(A - D, 4)
        main["interaction_saving_s"] = round(B + C - A - D, 4)
        main["combined_reduction_pct"] = round(100 * (A - D) / A, 3)
        main["gemm_reduction_pct"] = round(100 * (A - B) / A, 3)
        main["vae_reduction_pct"] = round(100 * (A - C) / A, 3)
        main["combined_speedup"] = round(A / D, 4)
    return [r for r in matrix if r is not clean]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    if not runs:
        print("no runs found", file=sys.stderr)
        return 1
    raw = []
    matrix = []
    perf_rows = []
    for tag, run in runs.items():
        args = run["meta"]["args"]
        rows = run["rows"]
        raw.extend({**r, "resolution_tag": tag} for r in rows)
        stats = {a: arm_stats([r for r in rows if r["arm"].startswith(a + "_")]) for a in ARMS}
        A = stats["baseline"]["wall_median_s"]
        B = stats["gemm_only"]["wall_median_s"]
        C = stats["vae_only"]["wall_median_s"]
        D = stats["combined"]["wall_median_s"]
        row = {
            "resolution": f"{args['width']}x{args['height']}",
            "steps": args["steps"],
            "tag": tag,
            "A_wall_s": A,
            "B_wall_s": B,
            "C_wall_s": C,
            "D_wall_s": D,
            "gemm_saving_s": round(A - B, 4) if A and B else None,
            "vae_saving_s": round(A - C, 4) if A and C else None,
            "combined_saving_s": round(A - D, 4) if A and D else None,
            "interaction_saving_s": round(B + C - A - D, 4) if all((A, B, C, D)) else None,
            "combined_reduction_pct": round(100 * (A - D) / A, 3) if A and D else None,
            "gemm_reduction_pct": round(100 * (A - B) / A, 3) if A and B else None,
            "vae_reduction_pct": round(100 * (A - C) / A, 3) if A and C else None,
            "combined_speedup": round(A / D, 4) if A and D else None,
            "A_ksampler_s": stats["baseline"]["ksampler_median_s"],
            "D_ksampler_s": stats["combined"]["ksampler_median_s"],
            "A_vae_s": stats["baseline"]["vae_median_s"],
            "D_vae_s": stats["combined"]["vae_median_s"],
            "A_peak_mb": round(stats["baseline"]["peak_sampled_bytes"] / 2**20, 1)
            if stats["baseline"]["peak_sampled_bytes"]
            else None,
            "D_peak_mb": round(stats["combined"]["peak_sampled_bytes"] / 2**20, 1)
            if stats["combined"]["peak_sampled_bytes"]
            else None,
            "A_torch_peak_alloc_mb": round(stats["baseline"]["peak_torch_alloc_bytes"] / 2**20, 1)
            if stats["baseline"]["peak_torch_alloc_bytes"]
            else None,
            "D_torch_peak_alloc_mb": round(stats["combined"]["peak_torch_alloc_bytes"] / 2**20, 1)
            if stats["combined"]["peak_torch_alloc_bytes"]
            else None,
            "n_per_arm": {a: stats[a]["n"] for a in ARMS},
            "A_wall_cv": stats["baseline"]["wall_cv"],
            "D_wall_cv": stats["combined"]["wall_cv"],
            "A_first_step_s": stats["baseline"]["first_step_median_s"],
            "A_steady_step_s": stats["baseline"]["steady_step_median_s"],
            "D_first_step_s": stats["combined"]["first_step_median_s"],
            "D_steady_step_s": stats["combined"]["steady_step_median_s"],
        }
        matrix.append(row)
        for arm in ARMS:
            perf_rows.append(
                {"resolution": row["resolution"], "steps": args["steps"], "arm": arm, **stats[arm]}
            )
    matrix = merge_clean_baseline(matrix)
    nums = num_status(runs)
    (OUT / "COMPOSITION_RAW_RESULTS.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in raw) + "\n"
    )
    fieldnames = []
    for row in matrix:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(OUT / "COMPOSITION_EXPERIMENT_MATRIX.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(matrix)
    with open(OUT / "COMPOSITION_PERFORMANCE_SCOREBOARD.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(perf_rows[0]))
        w.writeheader()
        w.writerows(perf_rows)
    with open(OUT / "COMPOSITION_NUMERICAL_SCOREBOARD.csv", "w", newline="") as f:
        fields = [
            "resolution",
            "round",
            "seed",
            "A_pixel",
            "B_pixel_exact",
            "C_pixel_exact",
            "D_pixel_exact",
            "A_latent",
            "B_latent_exact",
            "C_latent_exact",
            "D_latent_exact",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for n in nums:
            w.writerow(
                {
                    "resolution": n["resolution"],
                    "round": n["round"],
                    "seed": n["seed"],
                    "A_pixel": n["pixel_sha256"].get("baseline"),
                    "B_pixel_exact": n["pixel_exact"].get("gemm_only"),
                    "C_pixel_exact": n["pixel_exact"].get("vae_only"),
                    "D_pixel_exact": n["pixel_exact"].get("combined"),
                    "A_latent": (n.get("latent_sha256") or {}).get("baseline"),
                    "B_latent_exact": (n.get("latent_exact") or {}).get("gemm_only"),
                    "C_latent_exact": (n.get("latent_exact") or {}).get("vae_only"),
                    "D_latent_exact": (n.get("latent_exact") or {}).get("combined"),
                }
            )
    (OUT / "COMPOSITION_NUMERICAL_RESULTS.json").write_text(json.dumps(nums, indent=1))
    all_pixel = (
        all(all(v for k, v in n["pixel_exact"].items() if k != "baseline") for n in nums)
        if nums
        else False
    )
    all_latent = (
        all(
            all(v for k, v in (n.get("latent_exact") or {}).items() if k != "baseline")
            for n in nums
            if n.get("latent_exact")
        )
        if nums
        else False
    )
    verdict = {
        "mission": "QIR-KERNEL-2.1",
        "work_package": "Q24",
        "resolutions_completed": [m["resolution"] for m in matrix],
        "pixel_exact_all": all_pixel,
        "latent_exact_all": all_latent,
        "interaction": [
            {
                "resolution": m["resolution"],
                "interaction_saving_s": m["interaction_saving_s"],
                "combined_reduction_pct": m["combined_reduction_pct"],
            }
            for m in matrix
        ],
        "status": "PASS" if all_pixel else "FAIL",
    }
    (OUT / "Q24_GATE_VERDICT.json").write_text(json.dumps(verdict, indent=1))
    print("SUMMARIZED", len(matrix), "resolutions", "pixel_exact", all_pixel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
