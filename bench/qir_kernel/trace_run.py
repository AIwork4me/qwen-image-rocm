"""Run ONE traced generation against a fresh ComfyUI server.

The qir_fusion custom node writes every DiT forward to QIR_TRACE_DIR. This
script is for numerical qualification only; its timings are not reported as
performance evidence (tracing costs CPU/IO).

Example:
  python -m bench.qir_kernel.trace_run --unet qwen_image_2.1_turbo_int8_convrot.safetensors \
    --steps 8 --seed 42 --prompt p1-zh-scene --trace-dir /opt/work/traces/base \
    --image /opt/work/results/trace/base.png --tag trace-base
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench import comfyui_client  # noqa: E402
from bench.linux_w7900 import lab_env  # noqa: E402
from bench.linux_w7900.server import ComfyServer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet", required=True)
    ap.add_argument("--clip", default="qwen3vl_8b_bf16.safetensors")
    ap.add_argument("--vae", default="qwen_image_2.1_vae_bf16.safetensors")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", default="p1-zh-scene")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--tag", default="trace")
    ap.add_argument("--port", type=int, default=8191)
    ap.add_argument("--server-flag", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--sdp-mode", default="none")
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--cond-path", default=None,
                    help="use a frozen CONDITIONING tensor instead of CLIPTextEncode")
    args = ap.parse_args()

    trace_dir = Path(args.trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    env_vars = dict(os.environ)
    env_vars["QIR_TRACE_DIR"] = str(trace_dir)
    env_vars["QIR_TRACE_BLOCKS"] = os.environ.get("QIR_TRACE_BLOCKS", "0")
    for kv in args.env:
        k, _, v = kv.partition("=")
        env_vars[k] = v
    prompts = json.loads((REPO / "bench" / "prompts.json").read_text())
    pmap = {p["id"]: p for p in prompts["prompts"]}
    p = pmap[args.prompt]
    wf = comfyui_client.build_workflow(
        unet=args.unet, clip=args.clip, vae=args.vae, prompt=p["prompt"],
        negative=p["negative_prompt"], width=args.width, height=args.height,
        steps=args.steps, seed=args.seed, sampler=args.sampler,
        scheduler=args.scheduler, cfg=args.cfg)
    if args.cond_path:
        for node in wf.values():
            if node["class_type"] == "CLIPTextEncode":
                node["class_type"] = "QIRCondLoader"
                node["inputs"] = {"cond_path": args.cond_path}
    server = ComfyServer(port=args.port, log_path=Path(args.log),
                         server_flags=args.server_flag, env_vars=env_vars,
                         sdp_mode=args.sdp_mode)
    rec = {"tag": args.tag, "unet": args.unet, "steps": args.steps,
           "seed": args.seed, "prompt": args.prompt, "env": {k: v for k, v in env_vars.items()
           if k.startswith("QIR_")}, "server_flags": args.server_flag,
           "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.perf_counter()
    server.start()
    rec["server_boot_s"] = round(server.boot_s or 0, 2)
    try:
        lab_env.check_server_linux(server.base_url)
        comfyui_client.preflight_workflow(server.base_url, wf)
        mon = comfyui_client.RunMonitor(server.base_url)
        mon.start()
        try:
            t = time.perf_counter()
            pid = comfyui_client.post_prompt(server.base_url, wf, client_id=mon.client_id)
            hist = comfyui_client.wait_for_result(server.base_url, pid)
            wall = time.perf_counter() - t
        finally:
            mon.stop()
        s = mon.summarize(wf)
        png = comfyui_client.fetch_image(server.base_url, hist)
        Path(args.image).parent.mkdir(parents=True, exist_ok=True)
        Path(args.image).write_bytes(png)
        rec.update({
            "wall_s_traced_not_perf": round(wall, 3),
            "ksampler_s": s.get("ksampler_s"),
            "text_encode_s": s.get("text_encode_s"),
            "vae_decode_s": s.get("vae_decode_s"),
            "step_times_s": s.get("step_times_s"),
            "image_sha256": hashlib.sha256(png).hexdigest(),
            "image": str(args.image),
            "trace_files": len(list(trace_dir.glob("t*.pt"))),
            "status": "PASS",
        })
    except Exception as exc:  # noqa: BLE001
        import traceback
        rec.update({"status": "FAIL", "error": repr(exc), "traceback": traceback.format_exc()[-4000:]})
    finally:
        server.stop()
    Path(args.record).parent.mkdir(parents=True, exist_ok=True)
    Path(args.record).write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2)[-3000:])
    return 0 if rec.get("status") == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
