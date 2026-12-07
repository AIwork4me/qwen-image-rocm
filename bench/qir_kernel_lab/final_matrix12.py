"""QIR-1.2 final resolution matrix: safe profile + 22G memory profile."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bench import comfyui_client  # noqa: E402
from bench.linux_w7900.server import ComfyServer  # noqa: E402
from bench.qir_kernel_lab.run12 import build_gen_workflow  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8220)
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v
    env["QIR12_LAB_DIR"] = str(out / "lab")
    srv = ComfyServer(port=a.port, log_path=out / "server.log", env_vars=env)
    srv.start()
    safe = [
        (512, 512, "keep"),
        (768, 768, "keep"),
        (1024, 1024, "keep"),
        (1536, 1536, "keep"),
        (2048, 2048, "keep"),
        (1024, 768, "keep"),
        (2048, 1536, "keep"),
    ]
    mem = [(1024, 1024, "exclusive"), (1536, 1536, "exclusive"), (2048, 2048, "exclusive")]
    rows = []
    try:
        for phase, seq in (("safe", safe), ("memory22g", mem)):
            for i, (w, h, resid) in enumerate(seq):

                class A:
                    pass

                args = A()
                args.width = w
                args.height = h
                args.prompt = "p1-zh-scene"
                args.seed = 42
                args.steps = 8
                args.cond_path = "/opt/work/qir12/cond/p1-zh-scene.pt"
                args.unet = "qwen_image_2.1_turbo_int8_convrot.safetensors"
                args.vae = "qwen_image_2.1_vae_bf16.safetensors"
                args.save_latent = ""
                args.skip_vae = False
                args.sampler = "euler"
                args.scheduler = "simple"
                args.residency = resid
                args.tiled = False
                args.tile_size = 512
                args.overlap = 64
                args.ops_profile = False
                args.tag = f"{phase}_{w}x{h}"
                args.vae_mode = "lab"
                wf = build_gen_workflow(args)
                rm = comfyui_client.RunMonitor(srv.base_url)
                rm.start()
                t0 = time.perf_counter()
                rec = {"phase": phase, "w": w, "h": h, "residency": resid}
                try:
                    pid = comfyui_client.post_prompt(srv.base_url, wf, client_id=rm.client_id)
                    hist = comfyui_client.wait_for_result(srv.base_url, pid)
                    png = comfyui_client.fetch_image(srv.base_url, hist)
                    s = rm.summarize(wf)
                    p = out / f"{phase}_{w}x{h}.png"
                    p.write_bytes(png)
                    steps = [x for x in (s.get("step_times_s") or [])]
                    rec.update(
                        {
                            "wall_s": round(time.perf_counter() - t0, 3),
                            "ksampler_s": s.get("ksampler_s"),
                            "step_times_s": steps,
                            "image_sha256": hashlib.sha256(png).hexdigest(),
                            "pixel_sha256": hashlib.sha256(
                                np.asarray(Image.open(p)).tobytes()
                            ).hexdigest(),
                        }
                    )
                    lab = out / "lab"
                    c = sorted(
                        lab.glob(f"vae_{phase}_{w}x{h}_*.json"), key=lambda q: q.stat().st_mtime
                    )
                    if c:
                        v = json.loads(c[-1].read_text())
                        rec["vae_ms"] = v["decode_gpu_ms"]
                        rec["vae_peak_mb"] = v["peak_vram_mb"]
                except Exception as e:
                    rec["error"] = str(e)[:300]
                finally:
                    rm.stop()
                rows.append(rec)
                print(json.dumps(rec)[:350], flush=True)
    finally:
        srv.stop()
    (out / "matrix.json").write_text(json.dumps(rows, indent=1))
    print("FINAL_MATRIX_DONE")


if __name__ == "__main__":
    main()
