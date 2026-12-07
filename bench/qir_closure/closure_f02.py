# ruff: noqa: E402
import csv
import glob
import json
import os

outdir = "/opt/work/qir12/artifacts/closure_f02"
os.makedirs(outdir, exist_ok=True)
data = {}
raw = []
for f in sorted(glob.glob("/opt/work/qir_upstream/results/f02/*.json")):
    d = json.load(open(f))
    key = (d["tag"], d["mode"])
    data[key] = d
    for i, t in enumerate(d["times_ms"]):
        raw.append(
            dict(
                tag=d["tag"],
                mode=d["mode"],
                resolution=int(d["tag"][1:4]),
                iteration=i,
                event_ms=t,
                wall_ms=d["walls_ms"][i],
                peak_alloc=d["peak_alloc"],
                peak_reserved=d["peak_reserved"],
                dev_sampled_peak=d["dev_sampled_peak"],
                out_sha256=d["out_sha256"],
            )
        )
with open(f"{outdir}/VAE_PAIRED_BENCHMARK_RAW.jsonl", "w") as f:
    for r in raw:
        f.write(json.dumps(r) + "\n")
rows = []
for r in [1024, 1536, 2048]:
    off = data.get((f"v{r}", "off"))
    on = data.get((f"v{r}", "on"))
    offb = data.get((f"v{r}b", "off"))
    onb = data.get((f"v{r}b", "on"))

    def agg(d):
        return dict(
            p50=d["p50_ms"],
            mean=d["mean_ms"],
            min=d["min_ms"],
            max=d["max_ms"],
            p95=d["p95_ms"],
            wall=d["wall_p50"],
            peak_alloc=d["peak_alloc"],
            peak_res=d["peak_reserved"],
            dev=d["dev_sampled_peak"],
            n=d["iters"],
        )

    a, b = agg(off), agg(on)
    rows.append(
        dict(
            resolution=r,
            arm="Conv3D baseline",
            n=a["n"],
            p50_ms=a["p50"],
            mean_ms=a["mean"],
            min_ms=a["min"],
            max_ms=a["max"],
            p95_ms=a["p95"],
            wall_p50_ms=a["wall"],
            latency_reduction_pct=0,
            speedup=1.0,
            peak_alloc_bytes=a["peak_alloc"],
            peak_reserved_bytes=a["peak_res"],
            dev_sampled_peak_bytes=a["dev"],
            out_sha256=off["out_sha256"],
            recheck_p50_ms=offb["p50_ms"],
            dispatch="conv3d original",
        )
    )
    rows.append(
        dict(
            resolution=r,
            arm="QIR12 VAE Conv2D research",
            n=b["n"],
            p50_ms=b["p50"],
            mean_ms=b["mean"],
            min_ms=b["min"],
            max_ms=b["max"],
            p95_ms=b["p95"],
            wall_p50_ms=b["wall"],
            latency_reduction_pct=(a["p50"] - b["p50"]) / a["p50"] * 100,
            speedup=a["p50"] / b["p50"],
            peak_alloc_bytes=b["peak_alloc"],
            peak_reserved_bytes=b["peak_res"],
            dev_sampled_peak_bytes=b["dev"],
            out_sha256=on["out_sha256"],
            recheck_p50_ms=onb["p50_ms"],
            dispatch="conv2d guard-approved",
        )
    )
with open(f"{outdir}/FINAL_VAE_PHYSICAL_SCOREBOARD.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(
        r["resolution"],
        r["arm"],
        round(r["p50_ms"], 1),
        "red",
        round(r["latency_reduction_pct"], 2),
        "speedup",
        round(r["speedup"], 3),
        "recheck",
        round(r["recheck_p50_ms"], 1),
    )
json.dump(rows, open(f"{outdir}/FINAL_VAE_PHYSICAL_SCOREBOARD.json", "w"), indent=1)
