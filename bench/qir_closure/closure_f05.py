# ruff: noqa: E402
import csv
import json
import statistics

soak = json.load(open("/opt/work/qir12/artifacts/soak22g/soak.json"))
rows = soak["rows"]
outdir = "/opt/work/closure/repo/reports/qir-linux-research-1.2"
with open(f"{outdir}/FINAL_STABILITY_RECORDS.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")


def summarize(rs):
    return dict(
        n=len(rs),
        failures=sum(1 for r in rs if "error" in r),
        wall_p50=round(statistics.median([r["wall_s"] for r in rs if "wall_s" in r]), 3)
        if any("wall_s" in r for r in rs)
        else None,
        vae_ms_p50=round(statistics.median([r["vae_ms"] for r in rs if "vae_ms" in r]), 2)
        if any("vae_ms" in r for r in rs)
        else None,
        device_peak_mb_max=max((r.get("device_peak_mb", 0) for r in rs), default=0),
        vae_peak_mb_max=max((r.get("vae_peak_mb", 0) for r in rs), default=0),
    )


groups = {
    "1024x1024": [r for r in rows if r["w"] == 1024 and r["h"] == 1024],
    "2048x2048": [r for r in rows if r["w"] == 2048 and r["h"] == 2048],
    "mixed": [r for r in rows if not (r["w"] == r["h"] and r["w"] in (1024, 2048))],
}
summary = {
    "planned_desired": "100x1024 + 20x2048 + 10 mixed",
    "planned_executed_sequence": "20x1024 + 5x2048 + 5 mixed",
    "completed": sum(1 for r in rows if "error" not in r),
    "total": len(rows),
    "failures": soak["summary"]["failures"],
    "status": "PARTIAL" if len(rows) < 135 else "COMPLETE",
    "groups": {k: summarize(v) for k, v in groups.items()},
    "max_device_peak_mb": soak["summary"]["max_device_peak_mb"],
    "max_vae_peak_mb": soak["summary"]["vae_peak_mb_max"],
    "prompts": sorted(set(r["prompt"] for r in rows)),
    "resolutions": sorted(set((r["w"], r["h"]) for r in rows)),
    "memory_drift_1024_vae_peak_mb": max(
        (r.get("vae_peak_mb", 0) for r in groups["1024x1024"]), default=0
    )
    - min((r.get("vae_peak_mb", 0) for r in groups["1024x1024"]), default=0),
    "recovery": (
        "every image used exclusive VAE residency and triggered DiT reload; "
        "failures recorded and loop continued"
    ),
    "note": "bounded soak; not the full 100/20/10 production stability target",
}
json.dump(summary, open(f"{outdir}/FINAL_STABILITY_SUMMARY.json", "w"), indent=1)
# profile matrix
pm = []


def add(profile, res, dit, vae, wall, vram, quality, note):
    pm.append(
        dict(
            profile=profile,
            resolution=res,
            dit=dit,
            vae=vae,
            gpu_wall_s=wall,
            vram_gib_sampled=vram,
            quality=quality,
            note=note,
        )
    )


add(
    "QIR11-SAFE",
    1024,
    "7.462 s (3 seeds)",
    "0.902 s",
    "8.36 s",
    "13.3 GB (F04 sampler)",
    "pixel exact",
    "DiT+VAE component sum",
)
add(
    "QIR11-SAFE",
    2048,
    "41.718 s (3 seeds)",
    "3.662 s",
    "45.38 s",
    "27.2 GB (F04 sampler)",
    "pixel exact",
    "DiT+VAE component sum",
)
add(
    "QIR12-VAE-RESEARCH",
    1024,
    "7.462 s (3 seeds)",
    "0.503 s",
    "7.97 s",
    "n/a",
    "bitwise exact",
    "VAE specialization only",
)
add(
    "QIR12-VAE-RESEARCH",
    2048,
    "41.718 s (3 seeds)",
    "2.413 s",
    "44.13 s",
    "n/a",
    "bitwise exact",
    "VAE specialization only",
)
add(
    "QIR12-MEMORY-22G",
    1024,
    "soak step p50 ~0.874 s",
    "soak vae p50 %s ms" % summary["groups"]["1024x1024"]["vae_ms_p50"],
    "soak wall p50 %s s" % summary["groups"]["1024x1024"]["wall_p50"],
    "%.2f GiB max (sampled)" % (summary["groups"]["1024x1024"]["device_peak_mb_max"] / 1024),
    "pixel exact",
    "warm server soak",
)
add(
    "QIR12-MEMORY-22G",
    2048,
    "soak step ~5.08 s",
    "soak vae ~2.24 s",
    "soak wall p50 %s s" % summary["groups"]["2048x2048"]["wall_p50"],
    "%.2f GiB max (sampled)" % (summary["groups"]["2048x2048"]["device_peak_mb_max"] / 1024),
    "pixel exact",
    "warm server soak",
)
add(
    "QIR12-MEMORY-16G",
    2048,
    "40.649 s",
    "2.483 s",
    "60.71 s full process",
    "15.86 GiB (M06 sampled)",
    "bitwise exact",
    "no fused QKV; full run includes boot/model load",
)
add(
    "QIR-KERNEL-1.2",
    1536,
    "18.50 s (8 step)",
    "1.187 s",
    "19.69 s component sum",
    "n/a",
    "bitwise exact",
    "latent generated on the same code",
)
for r in groups["mixed"]:
    add(
        "QIR12-MEMORY-22G",
        f"{r['w']}x{r['h']}",
        "soak",
        "%s ms" % r.get("vae_ms"),
        "%s s" % r.get("wall_s"),
        "%.2f GiB" % (r.get("device_peak_mb", 0) / 1024),
        "not compared",
        "mixed soak",
    )
with open(f"{outdir}/FINAL_PROFILE_MATRIX.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(pm[0].keys()))
    w.writeheader()
    w.writerows(pm)
with open(f"{outdir}/FINAL_GPU_PIPELINE_SCOREBOARD.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["profile", "resolution", "gpu_wall_s", "sampled_peak_gib", "numerical", "source"])
    w.writerow(["Original baseline", "2048", 59.47, 25.886, "bitwise reference", "F03 M00"])
    w.writerow(["QIR-SAFE 1.1", "2048", 58.76, 26.806, "bitwise reference", "F03 M01"])
    w.writerow(["QIR12-MEMORY-22G", "2048", 60.86, 20.232, "bitwise identical", "F03 M02/M05"])
    w.writerow(["QIR12-MEMORY-16G", "2048", 60.71, 15.861, "bitwise identical", "F03 M06"])
    w.writerow(
        [
            "QIR12-MEMORY-22G warm soak",
            "1024",
            summary["groups"]["1024x1024"]["wall_p50"],
            round(summary["groups"]["1024x1024"]["device_peak_mb_max"] / 1024, 2),
            "pixel exact",
            "F05 soak",
        ]
    )
    w.writerow(
        [
            "QIR12-MEMORY-22G warm soak",
            "2048",
            summary["groups"]["2048x2048"]["wall_p50"],
            round(summary["groups"]["2048x2048"]["device_peak_mb_max"] / 1024, 2),
            "pixel exact",
            "F05 soak",
        ]
    )
json.dump(pm, open(f"{outdir}/FINAL_PROFILE_MATRIX.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
