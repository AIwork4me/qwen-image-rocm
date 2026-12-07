"""VAE-only matrix runner (QIR-1.2): many decode configs, one warm server.

Each config: residency (keep|exclusive), tiled flag, tile_size, overlap,
latent path. The QIRVAEDecode node writes a JSON record with CUDA-event
decode time, 20 ms sysfs VRAM peak and allocator peaks; this runner also
records the client-observed wall time and the PNG pixel hash.

Usage:
  python vae12_matrix.py --out DIR --latent-2048 L --latent-1024 L \
      --configs "untiled:keep:0:0:0:t2048, t1536:keep:1:1536:64:t2048, ..."
config = tag:residency:tiled:tile:overlap:latentkey[:ops]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench import comfyui_client  # noqa: E402
from bench.linux_w7900.server import ComfyServer  # noqa: E402


def build(latent_path, config, tag):
    vae_id, lat_id, dec_id, img_id = (
        f"vae_{uuid.uuid4().hex[:6]}",
        f"lat_{uuid.uuid4().hex[:6]}",
        f"dec_{uuid.uuid4().hex[:6]}",
        f"img_{uuid.uuid4().hex[:6]}",
    )
    residency, tiled, tile_size, overlap, ops = config
    return {
        vae_id: {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"},
        },
        lat_id: {"class_type": "QIRLatentLoad", "inputs": {"path": latent_path}},
        dec_id: {
            "class_type": "QIRVAEDecode",
            "inputs": {
                "samples": [lat_id, 0],
                "vae": [vae_id, 0],
                "residency": residency,
                "tiled": tiled,
                "tile_size": tile_size,
                "overlap": overlap,
                "tag": tag,
                "ops_profile": ops,
            },
        },
        img_id: {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": f"qir12_{tag}", "images": [dec_id, 0]},
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--latent-1024", default="")
    ap.add_argument("--latent-2048", default="")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--port", type=int, default=8197)
    ap.add_argument("--tag", default="vae_matrix")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()

    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v
    env["QIR12_LAB_DIR"] = str(out / "lab")
    server = ComfyServer(port=a.port, log_path=out / "server.log", env_vars=env)
    server.start()
    entries = []
    try:
        latents = {"t1024": a.latent_1024, "t2048": a.latent_2048}
        for spec in [s.strip() for s in a.configs.split(",") if s.strip()]:
            parts = spec.split(":")
            tag, residency, tiled, tile_size, overlap, lkey = parts[:6]
            ops = len(parts) > 6 and parts[6] == "ops"
            latent = latents[lkey]
            for rnd in range(a.rounds):
                wf = build(
                    latent, (residency, tiled == "1", int(tile_size), int(overlap), ops), tag
                )
                rm = comfyui_client.RunMonitor(server.base_url)
                rm.start()
                t0 = time.perf_counter()
                try:
                    pid = comfyui_client.post_prompt(server.base_url, wf, client_id=rm.client_id)
                    hist = comfyui_client.wait_for_result(server.base_url, pid)
                    wall = time.perf_counter() - t0
                    png = comfyui_client.fetch_image(server.base_url, hist)
                finally:
                    rm.stop()
                p = out / f"{tag}_r{rnd}.png"
                p.write_bytes(png)
                ev = {
                    "config": tag,
                    "round": rnd,
                    "wall_s": round(wall, 3),
                    "image_sha256": hashlib.sha256(png).hexdigest(),
                    "image_pixels_sha256": hashlib.sha256(
                        np.asarray(Image.open(p)).tobytes()
                    ).hexdigest(),
                }
                lab = out / "lab"
                cands = sorted(lab.glob(f"vae_{tag}_*.json"), key=lambda q: q.stat().st_mtime)
                if cands:
                    rec = json.loads(cands[-1].read_text())
                    ev.update(
                        {
                            "decode_gpu_ms": rec.get("decode_gpu_ms"),
                            "peak_vram_mb": rec.get("peak_vram_mb"),
                            "torch_peak_alloc_mb": round(
                                rec.get("torch_peak_alloc_bytes", 0) / 2**20, 1
                            ),
                            "torch_peak_reserved_mb": round(
                                rec.get("torch_peak_reserved_bytes", 0) / 2**20, 1
                            ),
                            "residency_after_vram_mb": round(
                                (rec.get("residency_after_vram_bytes") or 0) / 2**20, 1
                            ),
                            "image_sha_node": rec.get("image_sha256"),
                        }
                    )
                entries.append(ev)
                print(json.dumps(ev), flush=True)
    finally:
        server.stop()
    (out / "matrix.json").write_text(json.dumps(entries, indent=1))
    print("VAE_MATRIX_DONE", out / "matrix.json")


if __name__ == "__main__":
    main()
