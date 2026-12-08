"""Q27 DiT/VAE/whole-pipeline peak memory timeline (A and D arms)."""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench import comfyui_client  # noqa: E402
from bench.qir_kernel_21 import compose  # noqa: E402


def build_memory_workflow(args, seed, peak_path):
    wf = compose.build_workflow(args, seed, None, None)
    ks = next(i for i, n in wf.items() if n["class_type"] == "KSampler")
    dec = next(i for i, n in wf.items() if n["class_type"] == "VAEDecode")
    wf[f"dlat_{uuid.uuid4().hex[:8]}"] = {
        "class_type": "QIRPeakLatent",
        "inputs": {"samples": [ks, 0], "phase": "dit"},
    }
    wf[f"peak_{uuid.uuid4().hex[:8]}"] = {
        "class_type": "QIRPeakStats",
        "inputs": {"images": [dec, 0]},
    }
    return wf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/work/qir21/memory")
    ap.add_argument("--resolutions", default="1024x1024,1536x1152,2048x1536")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--port", type=int, default=8470)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in args.resolutions.split(","):
        w, h = (int(x) for x in spec.split("x"))
        for arm in ("A", "D"):
            env = dict(compose.ARM_ENV[arm])
            env["QIR_PEAK_PATH"] = str(out / f"peak_{spec}_{arm}.jsonl")
            Path(env["QIR_PEAK_PATH"]).unlink(missing_ok=True)
            server = compose.Server(args.port, out / f"server_{spec}_{arm}.log", env)
            server.start()
            try:
                ns = argparse.Namespace(
                    width=w,
                    height=h,
                    steps=args.steps,
                    seed=args.seed,
                    prompt="p1-zh-scene",
                    cond_path="/work/qir21/cond/p1-zh-scene.pt",
                    unet=compose.MODELS["unet"],
                    clip=compose.MODELS["clip"],
                    vae=compose.MODELS["vae"],
                    sampler="euler",
                    scheduler="simple",
                    cfg=1.0,
                    timeout=3600,
                )
                wf = build_memory_workflow(ns, args.seed, env["QIR_PEAK_PATH"])
                mon = compose.VramSampler()
                mon.start()
                rm = comfyui_client.RunMonitor(f"http://127.0.0.1:{args.port}")
                rm.start()
                t0 = time.perf_counter()
                try:
                    pid = comfyui_client.post_prompt(
                        f"http://127.0.0.1:{args.port}", wf, client_id=rm.client_id
                    )
                    hist = comfyui_client.wait_for_result(
                        f"http://127.0.0.1:{args.port}", pid, timeout_s=3600
                    )
                    png = comfyui_client.fetch_image(f"http://127.0.0.1:{args.port}", hist)
                    wall = time.perf_counter() - t0
                finally:
                    rm.stop()
                    mon.stop()
                s = rm.summarize(wf)
                peaks = []
                if Path(env["QIR_PEAK_PATH"]).exists():
                    peaks = [
                        json.loads(x)
                        for x in Path(env["QIR_PEAK_PATH"]).read_text().splitlines()
                        if x
                    ]
                rec = {
                    "resolution": spec,
                    "arm": arm,
                    "steps": args.steps,
                    "wall_s": round(wall, 4),
                    "ksampler_s": s.get("ksampler_s"),
                    "vae_s": s.get("vae_decode_s"),
                    "torch_peaks": peaks,
                    "sampled_peak_bytes": mon.peak,
                    "sampled_timeline": mon.samples,
                    "pixel_sha256": compose.pixel_sha(png)[0],
                    "pci_bdf": mon.bdf,
                }
                (out / f"memory_{spec}_{arm}.json").write_text(json.dumps(rec, indent=1))
                rows.append(rec)
                compose.log(
                    f"memory {spec} arm={arm} wall={rec['wall_s']} "
                    f"peak={mon.peak / 2**30 if mon.peak else None}GiB"
                )
            finally:
                server.stop()
    with open(out / "MEMORY_TIMELINE.jsonl", "w") as f:
        for r in rows:
            f.write(
                json.dumps({k: v for k, v in r.items() if k != "sampled_timeline"}, sort_keys=True)
                + "\n"
            )
    print("MEMORY_TIMELINE_DONE", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
