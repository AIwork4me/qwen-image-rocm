"""QIR-1.2 stability/recovery soak on the selected memory profile.

One warm server, many prompts/seeds/resolutions, exclusive VAE residency each
image. Records per-image wall/step times, sysfs device VRAM peak, and the
QIRVAEDecode node record. A failed request is recorded and the loop continues
(OOM/recovery check). Prompt/seed/resolution changes exercise prefix-cache and
conditioning invalidation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bench import comfyui_client  # noqa: E402
from bench.linux_w7900.server import ComfyServer  # noqa: E402
from bench.qir_kernel_lab.run12 import build_gen_workflow  # noqa: E402


def vram_path():
    import subprocess

    out = subprocess.check_output(
        ["rocm-smi", "--showbus", "--csv", "--loglevel", "error"], text=True
    )
    for line in out.splitlines():
        p = line.strip().split(",")
        if len(p) >= 2 and p[1].count(":") == 2:
            q = f"/sys/bus/pci/devices/{p[1].strip()}/mem_info_vram_used"
            if os.path.exists(q):
                return q
    return "/sys/class/drm/card2/device/mem_info_vram_used"


class Mon(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.path = path
        self.stop_evt = threading.Event()
        self.peak = 0

    def run(self):
        while not self.stop_evt.is_set():
            try:
                v = int(open(self.path).read().strip())
                self.peak = max(self.peak, v)
            except Exception:
                pass
            self.stop_evt.wait(0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8219)
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v
    env["QIR12_LAB_DIR"] = str(out / "lab")
    server = ComfyServer(port=a.port, log_path=out / "server.log", env_vars=env)
    server.start()
    seq = []
    prompts = ["p1-zh-scene", "p2-en-scene", "p3-poster-text"]
    for i in range(20):
        seq.append((1024, 1024, prompts[i % 3], 1000 + i))
    for i in range(5):
        seq.append((2048, 2048, prompts[i % 3], 2000 + i))
    mixed = [
        (768, 768, prompts[0], 3000),
        (1024, 768, prompts[1], 3001),
        (1536, 1536, prompts[2], 3002),
        (1024, 1024, prompts[1], 3003),
        (2048, 1536, prompts[0], 3004),
    ]
    seq += mixed
    rows = []
    failures = 0
    vp = vram_path()
    try:
        for i, (w, h, p, seed) in enumerate(seq):

            class A:
                pass

            args = A()
            args.width = w
            args.height = h
            args.prompt = p
            args.seed = seed
            args.steps = 8
            args.cond_path = f"/opt/work/qir12/cond/{p}.pt"
            args.unet = "qwen_image_2.1_turbo_int8_convrot.safetensors"
            args.vae = "qwen_image_2.1_vae_bf16.safetensors"
            args.save_latent = ""
            args.skip_vae = False
            args.sampler = "euler"
            args.scheduler = "simple"
            args.residency = "exclusive"
            args.tiled = False
            args.tile_size = 512
            args.overlap = 64
            args.ops_profile = False
            args.tag = f"soak{i}"
            args.vae_mode = "lab"
            wf = build_gen_workflow(args)
            mon = Mon(vp)
            mon.start()
            rm = comfyui_client.RunMonitor(server.base_url)
            rm.start()
            t0 = time.perf_counter()
            rec = {"i": i, "w": w, "h": h, "prompt": p, "seed": seed}
            try:
                pid = comfyui_client.post_prompt(server.base_url, wf, client_id=rm.client_id)
                hist = comfyui_client.wait_for_result(server.base_url, pid)
                png = comfyui_client.fetch_image(server.base_url, hist)
                s = rm.summarize(wf)
                pth = out / f"soak_{i:03d}.png"
                pth.write_bytes(png)
                rec.update(
                    {
                        "wall_s": round(time.perf_counter() - t0, 3),
                        "ksampler_s": s.get("ksampler_s"),
                        "step_times_s": s.get("step_times_s"),
                        "image_sha256": hashlib.sha256(png).hexdigest(),
                        "pixel_sha256": hashlib.sha256(
                            np.asarray(Image.open(pth)).tobytes()
                        ).hexdigest(),
                    }
                )
                # find node record
                cands = sorted(
                    (out / "lab").glob(f"vae_soak{i}_*.json"), key=lambda q: q.stat().st_mtime
                )
                if cands:
                    vr = json.loads(cands[-1].read_text())
                    rec["vae_ms"] = vr["decode_gpu_ms"]
                    rec["vae_peak_mb"] = vr["peak_vram_mb"]
            except Exception as e:
                failures += 1
                rec["error"] = str(e)[:400]
            finally:
                rm.stop()
                mon.stop_evt.set()
                mon.join(timeout=2)
            rec["device_peak_mb"] = round(mon.peak / 2**20, 1)
            rows.append(rec)
            print(json.dumps(rec)[:400], flush=True)
    finally:
        server.stop()
    summary = {
        "images": len(rows),
        "failures": failures,
        "max_device_peak_mb": max((r.get("device_peak_mb", 0) for r in rows), default=0),
        "vae_peak_mb_max": max((r.get("vae_peak_mb", 0) for r in rows), default=0),
    }
    (out / "soak.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print("SOAK_DONE", json.dumps(summary))


if __name__ == "__main__":
    main()
