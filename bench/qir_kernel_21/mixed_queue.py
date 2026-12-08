"""Q27.3 bounded mixed queue on the combined arm (single worker, one restart)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench.qir_kernel_21 import compose  # noqa: E402


def request_plan(n: int):
    plan = []
    base = [
        (1024, 1024, 24, "p1-zh-scene", 42),
        (1024, 1024, 24, "p1-zh-scene", 42),
        (1024, 1024, 24, "p2-en-scene", 43),
        (1024, 1024, 24, "p3-poster-text", 44),
        (1536, 1152, 24, "p1-zh-scene", 45),
        (1920, 1088, 24, "p1-zh-scene", 46),
        (896, 1152, 24, "p1-zh-scene", 47),
        (1024, 1024, 40, "p1-zh-scene", 48),
        (1024, 1024, 24, "p1-zh-scene", 49),
        (1024, 1024, 40, "p3-poster-text", 50),
        (1536, 1152, 24, "p2-en-scene", 51),
        (1920, 1088, 24, "p3-poster-text", 52),
        (1024, 1024, 24, "p1-zh-scene", 42),
        (1024, 1024, 40, "p1-zh-scene", 53),
        (1536, 2048, 24, "p1-zh-scene", 54),
        (1024, 1024, 24, "p2-en-scene", 55),
        (1536, 1152, 24, "p1-zh-scene", 56),
        (2048, 1536, 24, "p1-zh-scene", 57),
        (1024, 1024, 24, "p3-poster-text", 58),
        (1920, 1088, 24, "p1-zh-scene", 59),
        (1024, 1024, 40, "p2-en-scene", 60),
        (1536, 2048, 24, "p1-zh-scene", 61),
        (896, 1152, 24, "p1-zh-scene", 62),
        (1024, 1024, 24, "p1-zh-scene", 42),
        (1536, 1152, 24, "p1-zh-scene", 63),
        (1024, 1024, 40, "p1-zh-scene", 64),
        (1024, 1024, 24, "p2-en-scene", 65),
        (1920, 1088, 24, "p1-zh-scene", 66),
        (1024, 1024, 24, "p3-poster-text", 67),
        (1024, 1024, 24, "p1-zh-scene", 42),
    ]
    for i, item in enumerate(base):
        if len(plan) >= n:
            break
        plan.append(
            {"index": i + 1, **dict(zip(("width", "height", "steps", "prompt", "seed"), item))}
        )
    return plan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8450)
    ap.add_argument("--restart-after", type=int, default=15)
    ap.add_argument("--reload-every", type=int, default=10)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = request_plan(args.requests)
    env = dict(compose.ARM_ENV["D"])
    env["QIR21_VAE_RECEIPT"] = str(out / "vae_receipts.jsonl")
    env["QIR_PEAK_PATH"] = str(out / "peak.jsonl")
    server = compose.Server(args.port, out / "server.log", env)
    server.start()
    results = []
    failures = []
    first_pixel = {}
    try:
        for item in plan:
            if item["index"] - 1 == args.restart_after:
                compose.log("worker restart mid-queue")
                server.stop()
                server = compose.Server(args.port, out / f"server_restart_{item['index']}.log", env)
                server.start()
            if args.reload_every and item["index"] % args.reload_every == 0:
                try:
                    import requests

                    requests.post(
                        f"http://127.0.0.1:{args.port}/free",
                        json={"unload_models": True},
                        timeout=120,
                    )
                    compose.log(f"request {item['index']}: requested model reload via /free")
                    item["reload"] = True
                except Exception as exc:  # noqa: BLE001
                    item["reload_error"] = str(exc)
            cond = f"/work/qir21/cond/{item['prompt']}.pt"
            ns = argparse.Namespace(
                width=item["width"],
                height=item["height"],
                steps=item["steps"],
                seed=item["seed"],
                prompt=item["prompt"],
                cond_path=cond,
                unet=compose.MODELS["unet"],
                clip=compose.MODELS["clip"],
                vae=compose.MODELS["vae"],
                sampler="euler",
                scheduler="simple",
                cfg=1.0,
                timeout=3600,
            )
            tag = (
                f"q{item['index']:02d}_{item['width']}x{item['height']}"
                f"_s{item['steps']}_{item['prompt']}"
            )
            t0 = time.perf_counter()
            try:
                rec = compose.run_generation(
                    ns, args.port, item["seed"], out / "images", tag, None, str(out / "peak.jsonl")
                )
                rec.update(item)
                rec["dry_wall_s"] = round(time.perf_counter() - t0, 4)
                key = (item["width"], item["height"], item["steps"], item["prompt"], item["seed"])
                if key in first_pixel:
                    rec["duplicate_pixel_exact"] = rec["pixel_sha256"] == first_pixel[key]
                    if not rec["duplicate_pixel_exact"]:
                        failures.append({"request": tag, "error": "duplicate not pixel exact"})
                else:
                    first_pixel[key] = rec["pixel_sha256"]
                results.append(rec)
                compose.log(
                    f"{tag} wall={rec['wall_s']}s ks={rec['ksampler_s']}s "
                    f"peak={rec['vram_sampled_peak_mb']}MB"
                )
            except Exception as exc:  # noqa: BLE001
                failures.append({"request": tag, "error": f"{type(exc).__name__}: {exc}"})
                compose.log(f"FAIL {tag}: {exc}")
    finally:
        server.stop()
    walls = [r["wall_s"] for r in results]
    summary = {
        "planned": len(plan),
        "completed": len(results),
        "failures": failures,
        "wall_median_s": round(statistics.median(walls), 4) if walls else None,
        "wall_p95_s": round(sorted(walls)[int(0.95 * (len(walls) - 1))], 4) if walls else None,
        "peak_sampled_bytes": max(
            (r["vram_sampled_peak_bytes"] for r in results if r.get("vram_sampled_peak_bytes")),
            default=None,
        ),
        "duplicates_pixel_exact": all(r.get("duplicate_pixel_exact", True) for r in results),
        "resolutions": sorted({f"{r['width']}x{r['height']}" for r in results}),
        "steps": sorted({r["steps"] for r in results}),
        "reloads": sum(1 for r in results if r.get("reload")),
        "worker_restarts": 1 if len(results) > args.restart_after else 0,
        "long_window": "PRODUCT_LONG_WINDOW_PENDING",
    }
    with open(out / "MIXED_QUEUE_RAW_RESULTS.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    (out / "STABILITY_SUMMARY.json").write_text(json.dumps(summary, indent=1))
    print("MIXED_QUEUE_DONE", json.dumps(summary))
    return 0 if not failures else 9


if __name__ == "__main__":
    raise SystemExit(main())
