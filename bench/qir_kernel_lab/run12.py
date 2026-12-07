"""QIR-KERNEL-1.2 single-pass runner: DiT->latent, VAE-only, or combined.

Modes:
  gen  frozen conditioning -> KSampler -> optional frozen-latent save -> VAE
       decode (standard VAEDecode or QIRVAEDecode) -> PNG
  vae  frozen latent -> QIRVAEDecode -> PNG (no DiT loaded)

Every round is a fresh workflow submission to the same warm server process.
Round 0 is a warm-up with a shifted seed and is excluded from summaries by
the analysis layer. QIRVAEDecode writes its own JSON record (CUDA-event time,
sysfs peak VRAM, torch allocator peaks) into QIR12_LAB_DIR.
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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench import comfyui_client  # noqa: E402
from bench.linux_w7900 import lab_env  # noqa: E402
from bench.linux_w7900.server import ComfyServer  # noqa: E402


def _nid(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def build_gen_workflow(a):
    prompts = json.loads((REPO / "bench" / "prompts.json").read_text())
    pmap = {p["id"]: p for p in prompts["prompts"]}
    _ = pmap[a.prompt]
    unet_id, pos_id, neg_id = _nid("unet"), _nid("pos"), _nid("neg")
    latent_id, ks_id = _nid("latent"), _nid("ks")
    wf = {
        unet_id: {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": a.unet, "weight_dtype": "default"},
        },
        pos_id: {
            "class_type": "QIRCondLoader",
            "inputs": {"cond_path": a.cond_path},
        },
        neg_id: {
            "class_type": "QIRCondLoader",
            "inputs": {"cond_path": a.cond_path},
        },
        latent_id: {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": a.width, "height": a.height, "batch_size": 1},
        },
        ks_id: {
            "class_type": "KSampler",
            "inputs": {
                "seed": a.seed,
                "steps": a.steps,
                "cfg": 1.0,
                "sampler_name": a.sampler,
                "scheduler": a.scheduler,
                "denoise": 1.0,
                "model": [unet_id, 0],
                "positive": [pos_id, 0],
                "negative": [neg_id, 0],
                "latent_image": [latent_id, 0],
            },
        },
    }
    tail = ks_id
    if a.save_latent:
        ls_id = _nid("lsave")
        wf[ls_id] = {
            "class_type": "QIRLatentSave",
            "inputs": {"samples": [ks_id, 0], "path": a.save_latent},
        }
        tail = ls_id
    if a.skip_vae:
        if not a.save_latent:
            null_id = _nid("null")
            wf[null_id] = {
                "class_type": "QIRNullOut",
                "inputs": {"samples": [ks_id, 0]},
            }
        return wf
    vae_id = _nid("vae")
    wf[vae_id] = {
        "class_type": "VAELoader",
        "inputs": {"vae_name": a.vae},
    }
    if a.vae_mode == "standard":
        dec_id = _nid("dec")
        wf[dec_id] = {
            "class_type": "VAEDecode",
            "inputs": {"samples": [tail, 0], "vae": [vae_id, 0]},
        }
    else:
        dec_id = _nid("dec")
        wf[dec_id] = {
            "class_type": "QIRVAEDecode",
            "inputs": {
                "samples": [tail, 0],
                "vae": [vae_id, 0],
                "residency": a.residency,
                "tiled": bool(a.tiled),
                "tile_size": a.tile_size,
                "overlap": a.overlap,
                "tag": f"{a.tag}_r{{round}}",
                "ops_profile": bool(a.ops_profile),
            },
        }
    img_id = _nid("save")
    wf[img_id] = {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": f"qir12_{a.tag}", "images": [dec_id, 0]},
    }
    return wf


def build_vae_workflow(a):
    vae_id, lat_id, dec_id, img_id = (
        _nid("vae"),
        _nid("lat"),
        _nid("dec"),
        _nid("save"),
    )
    wf = {
        vae_id: {"class_type": "VAELoader", "inputs": {"vae_name": a.vae}},
        lat_id: {
            "class_type": "QIRLatentLoad",
            "inputs": {"path": a.latent_path},
        },
        dec_id: {
            "class_type": "QIRVAEDecode",
            "inputs": {
                "samples": [lat_id, 0],
                "vae": [vae_id, 0],
                "residency": a.residency,
                "tiled": bool(a.tiled),
                "tile_size": a.tile_size,
                "overlap": a.overlap,
                "tag": f"{a.tag}_r{{round}}",
                "ops_profile": bool(a.ops_profile),
            },
        },
        img_id: {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": f"qir12_{a.tag}", "images": [dec_id, 0]},
        },
    }
    return wf


def _rewrite_round(wf, rnd):
    for node in wf.values():
        for k, v in list(node["inputs"].items()):
            if isinstance(v, str) and "{round}" in v:
                node["inputs"][k] = v.replace("{round}", str(rnd))
        if node["class_type"] == "KSampler":
            node["inputs"]["seed"] = node["inputs"]["seed"]


def run(a):
    out_dir = Path(a.out) / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    env_vars = dict(os.environ)
    for kv in a.env:
        k, _, v = kv.partition("=")
        env_vars[k] = v
    env_vars.setdefault("QIR12_LAB_DIR", str(out_dir / "lab"))
    server = ComfyServer(
        port=a.port,
        log_path=out_dir / "server.log",
        env_vars=env_vars,
        server_flags=a.server_flag,
    )
    rec = {
        "tag": a.tag,
        "args": {k: v for k, v in vars(a).items() if k != "env"},
        "env": {
            k: env_vars.get(k)
            for k in (
                "QIR_GEMM11",
                "QIR_FUSE_QKV",
                "QIR12_ATTN_DIR",
                "QIR12_LAB_DIR",
                "QIR_PROFILE_DIR",
                "QIR_PROFILE_CALL",
                "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL",
            )
        },
        "rounds": [],
    }
    server.start()
    rec["server_boot_s"] = round(server.boot_s or 0, 2)
    try:
        lab_env.check_server_linux(server.base_url)
        base_seed = a.seed
        for rnd in range(a.rounds + 1):
            a.seed = base_seed + (1000003 if rnd == 0 else 0)
            wf = build_gen_workflow(a) if a.mode == "gen" else build_vae_workflow(a)
            _rewrite_round(wf, rnd)
            rm = comfyui_client.RunMonitor(server.base_url)
            rm.start()
            t0 = time.perf_counter()
            try:
                pid = comfyui_client.post_prompt(server.base_url, wf, client_id=rm.client_id)
                hist = comfyui_client.wait_for_result(server.base_url, pid)
                wall = time.perf_counter() - t0
                try:
                    png = comfyui_client.fetch_image(server.base_url, hist)
                except RuntimeError:
                    png = None
            finally:
                rm.stop()
            p = out_dir / f"{a.tag}_r{rnd}.png"
            if png is not None:
                p.write_bytes(png)
            s = rm.summarize(wf)
            ev = {
                "round": rnd,
                "seed": a.seed,
                "wall_s": round(wall, 4),
                "vram_peak_mb": round(rm.vram_peak_mb, 1),
                "image": str(p),
                "image_sha256": hashlib.sha256(png).hexdigest() if png else None,
                "ksampler_s": s.get("ksampler_s"),
                "text_encode_s": s.get("text_encode_s"),
                "vae_decode_s": s.get("vae_decode_s"),
                "step_times_s": s.get("step_times_s"),
            }
            rec["rounds"].append(ev)
            print(json.dumps({"tag": a.tag, **ev}), flush=True)
    finally:
        server.stop()
    (out_dir / "record.json").write_text(json.dumps(rec, indent=1))
    print("RUN12_DONE", out_dir / "record.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gen", "vae"], default="gen")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", default="p1-zh-scene")
    ap.add_argument("--cond-path", default="")
    ap.add_argument("--latent-path", default="")
    ap.add_argument("--save-latent", default="")
    ap.add_argument("--skip-vae", action="store_true")
    ap.add_argument("--unet", default="qwen_image_2.1_turbo_int8_convrot.safetensors")
    ap.add_argument("--vae", default="qwen_image_2.1_vae_bf16.safetensors")
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--vae-mode", default="lab", choices=["standard", "lab"])
    ap.add_argument("--residency", default="keep", choices=["keep", "exclusive"])
    ap.add_argument("--tiled", action="store_true")
    ap.add_argument("--tile-size", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--ops-profile", action="store_true")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8195)
    ap.add_argument("--server-flag", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    run(a)


if __name__ == "__main__":
    main()
