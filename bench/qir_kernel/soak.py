"""Extended stability soak: sequential requests against one resident server.

Records one JSONL row per request (timing, VRAM, image identity), detects
OOM/timeouts without stopping the whole run, and reports VRAM drift.

Example:
  python -m bench.qir_kernel.soak --out /opt/work/results/soak --runs 100 \
      --resolutions 1024 --unet qwen_image_2.1_turbo_int8_convrot.safetensors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bench import comfyui_client
from bench.linux_w7900 import lab_env
from bench.linux_w7900.server import ComfyServer

PROMPTS = json.loads((Path(__file__).resolve().parents[2] / "bench" / "prompts.json").read_text())
SEEDS = PROMPTS["seeds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet", default="qwen_image_2.1_turbo_int8_convrot.safetensors")
    ap.add_argument("--clip", default="qwen3vl_8b_bf16.safetensors")
    ap.add_argument("--vae", default="qwen_image_2.1_vae_bf16.safetensors")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--resolutions", default="1024")
    ap.add_argument("--alternate", action="store_true",
                    help="alternate the listed resolutions each request")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8193)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--server-flag", action="append", default=[])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env_vars = dict(__import__("os").environ)
    for kv in args.env:
        k, _, v = kv.partition("=")
        env_vars[k] = v
    resolutions = [int(x) for x in args.resolutions.split(",")]
    server = ComfyServer(port=args.port, log_path=out / "server.log",
                         server_flags=args.server_flag, env_vars=env_vars)
    server.start()
    records = []
    jsonl = out / "SOAK_RECORDS.jsonl"
    t_start = time.time()
    try:
        lab_env.check_server_linux(server.base_url)
        for i in range(args.runs):
            res = resolutions[i % len(resolutions)] if args.alternate else resolutions[0]
            p = PROMPTS["prompts"][i % len(PROMPTS["prompts"])]
            seed = SEEDS[(i // len(PROMPTS["prompts"])) % len(SEEDS)]
            wf = comfyui_client.build_workflow(
                unet=args.unet, clip=args.clip, vae=args.vae,
                prompt=p["prompt"], negative=p["negative_prompt"],
                width=res, height=res, steps=args.steps, seed=seed,
                sampler="euler", scheduler="simple", cfg=1.0)
            mon = comfyui_client.RunMonitor(server.base_url)
            mon.start()
            rec = {"i": i, "resolution": res, "prompt": p["id"], "seed": seed,
                   "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            try:
                t0 = time.perf_counter()
                pid = comfyui_client.post_prompt(server.base_url, wf, client_id=mon.client_id)
                hist = comfyui_client.wait_for_result(server.base_url, pid, timeout_s=600)
                total = time.perf_counter() - t0
                png = comfyui_client.fetch_image(server.base_url, hist)
                s = mon.summarize(wf)
                rec.update({"status": "PASS", "total_s": round(total, 3),
                            "ksampler_s": s.get("ksampler_s"),
                            "step_times_s": s.get("step_times_s"),
                            "vae_s": s.get("vae_decode_s"),
                            "vram_peak_mb": s.get("vram_peak_mb"),
                            "image_bytes": len(png),
                            "image_sha256": hashlib.sha256(png).hexdigest()})
                if len(png) < 10000 or not png.startswith(b"\x89PNG"):
                    rec["status"] = "FAIL"
                    rec["error"] = "invalid PNG"
            except Exception as exc:  # noqa: BLE001
                rec.update({"status": "FAIL", "error": repr(exc)[:500]})
            finally:
                mon.stop()
            rec["elapsed_s"] = round(time.time() - t_start, 2)
            records.append(rec)
            with open(jsonl, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{i+1}/{args.runs}] {rec['status']} {res}² {rec.get('total_s')}s "
                  f"ks={rec.get('ksampler_s')} vram={rec.get('vram_peak_mb')}", flush=True)
            if rec["status"] != "PASS":
                # controlled recovery: ask ComfyUI to unload and continue
                try:
                    server.free_memory()
                    time.sleep(5)
                except Exception:  # noqa: BLE001
                    pass
    finally:
        server.stop()
    ok = [r for r in records if r["status"] == "PASS"]
    summary = {"runs_requested": args.runs, "runs_completed": len(records),
               "pass": len(ok), "fail": len(records) - len(ok),
               "resolutions": resolutions, "alternate": args.alternate,
               "steps": args.steps}
    if ok:
        for k in ("total_s", "ksampler_s", "vram_peak_mb"):
            vals = [r[k] for r in ok if isinstance(r.get(k), (int, float))]
            if vals:
                summary[k] = {"median": statistics.median(vals), "min": min(vals),
                              "max": max(vals), "first": vals[:5], "last": vals[-5:]}
        import numpy as np
        vr = [r["vram_peak_mb"] for r in ok if isinstance(r.get("vram_peak_mb"), (int, float))]
        if len(vr) > 5:
            slope = float(np.polyfit(range(len(vr)), vr, 1)[0])
            summary["vram_slope_mb_per_run"] = round(slope, 4)
        tt = [r["total_s"] for r in ok]
        if len(tt) > 5:
            summary["total_slope_s_per_run"] = round(float(np.polyfit(range(len(tt)), tt, 1)[0]), 6)
    (out / "SOAK_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
