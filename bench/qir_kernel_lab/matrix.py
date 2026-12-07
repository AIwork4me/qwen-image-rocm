"""Resolution matrix: one server, warm model, per-shape Contract-B timings."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bench import comfyui_client  # noqa: E402
from bench.linux_w7900 import lab_env  # noqa: E402
from bench.linux_w7900.server import ComfyServer  # noqa: E402
from bench.qir_kernel_lab.run_ab import Monitor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond-path", required=True)
    ap.add_argument("--prompt", default="p1-zh-scene")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--unet", default="qwen_image_2.1_turbo_int8_convrot.safetensors")
    ap.add_argument(
        "--res", default="512x512,768x768,1024x1024,1536x1536,2048x2048,1024x768,1536x1024"
    )
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8193)
    ap.add_argument("--rounds", type=int, default=1)
    args = ap.parse_args()
    env_vars = dict(__import__("os").environ)
    for kv in args.env:
        k, _, v = kv.partition("=")
        env_vars[k] = v
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads((REPO / "bench/prompts.json").read_text())
    pmap = {p["id"]: p for p in prompts["prompts"]}
    p = pmap[args.prompt]
    server = ComfyServer(port=args.port, log_path=out / "server.log", env_vars=env_vars)
    server.start()
    recs = []
    try:
        lab_env.check_server_linux(server.base_url)
        for spec in args.res.split(","):
            w, h = [int(x) for x in spec.split("x")]
            wf = comfyui_client.build_workflow(
                unet=args.unet,
                clip="qwen3vl_8b_bf16.safetensors",
                vae="qwen_image_2.1_vae_bf16.safetensors",
                prompt=p["prompt"],
                negative=p["negative_prompt"],
                width=w,
                height=h,
                steps=args.steps,
                seed=args.seed,
                sampler="euler",
                scheduler="simple",
                cfg=1.0,
                tiled_vae=args.tiled_vae,
                vae_tile_size=args.vae_tile,
                vae_overlap=args.vae_overlap,
            )
            for node in wf.values():
                if node["class_type"] == "CLIPTextEncode":
                    node["class_type"] = "QIRCondLoader"
                    node["inputs"] = {"cond_path": args.cond_path}
            comfyui_client.preflight_workflow(server.base_url, wf)
            for r in range(args.rounds + 1):
                mon = Monitor(server.base_url)
                mon.start()
                rm = comfyui_client.RunMonitor(server.base_url)
                rm.start()
                t0 = time.perf_counter()
                try:
                    pid = comfyui_client.post_prompt(server.base_url, wf, client_id=rm.client_id)
                    hist = comfyui_client.wait_for_result(server.base_url, pid)
                    png = comfyui_client.fetch_image(server.base_url, hist)
                finally:
                    rm.stop()
                    mon.end()
                wall = time.perf_counter() - t0
                ip = out / f"{w}x{h}_r{r}.png"
                ip.write_bytes(png)
                s = rm.summarize(wf)
                rec = dict(
                    res=spec,
                    w=w,
                    h=h,
                    round=r,
                    wall_s=round(wall, 4),
                    ksampler_s=s.get("ksampler_s"),
                    vae_decode_s=s.get("vae_decode_s"),
                    step_times_s=s.get("step_times_s"),
                    vram_peak_mb=round(mon.vram, 1),
                    image=str(ip),
                    image_sha256=hashlib.sha256(png).hexdigest(),
                )
                print(json.dumps(rec), flush=True)
                recs.append(rec)
                del png
                torch.cuda.empty_cache()
    finally:
        server.stop()
    (out / "matrix.json").write_text(json.dumps({"args": vars(args), "records": recs}, indent=1))
    print("MATRIX_DONE", out / "matrix.json")


if __name__ == "__main__":
    main()
