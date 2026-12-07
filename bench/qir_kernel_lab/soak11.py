"""QIR-KERNEL-1.1 stability soak: repeated Contract-B generations, varied
prompts/seeds/resolutions, one server, explicit VRAM and failure records."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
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


def vram_now():
    r = subprocess.run(
        ["rocm-smi", "--showmeminfo", "vram", "--csv", "--loglevel", "error"],
        capture_output=True,
        text=True,
    )
    try:
        return int([c.strip() for c in r.stdout.splitlines()[1].split(",")][-1]) / 2**20
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n1024", type=int, default=100)
    ap.add_argument("--n2048", type=int, default=20)
    ap.add_argument("--port", type=int, default=8194)
    ap.add_argument("--tile2048", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=128)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads((REPO / "bench/prompts.json").read_text())["prompts"]
    conds = {}
    for p in prompts:
        cand = Path("/opt/work/cond") / f"{p['id']}.pt"
        conds[p["id"]] = str(cand if cand.exists() else "/opt/work/cond/p1_s42.pt")
    env = dict(os.environ)
    env.update(
        {"QIR_FUSE_QKV": "1", "QIR_GEMM11": "1", "QIR_GEMM11_LOG": str(out / "qir_gemm11.log")}
    )
    srv = ComfyServer(port=args.port, log_path=out / "server.log", env_vars=env)
    srv.start()
    recs = []
    free_start = vram_now()

    def one(i, w, h, tiled, tile):
        p = prompts[i % len(prompts)]
        seed = 42 + i * 7919
        wf = comfyui_client.build_workflow(
            unet="qwen_image_2.1_turbo_int8_convrot.safetensors",
            clip="qwen3vl_8b_bf16.safetensors",
            vae="qwen_image_2.1_vae_bf16.safetensors",
            prompt=p["prompt"],
            negative=p["negative_prompt"],
            width=w,
            height=h,
            steps=8,
            seed=seed,
            sampler="euler",
            scheduler="simple",
            cfg=1.0,
            tiled_vae=tiled,
            vae_tile_size=tile,
            vae_overlap=args.overlap,
        )
        for node in wf.values():
            if node["class_type"] == "CLIPTextEncode":
                node["class_type"] = "QIRCondLoader"
                node["inputs"] = {"cond_path": conds[p["id"]]}
        mon = Monitor(srv.base_url)
        mon.start()
        rm = comfyui_client.RunMonitor(srv.base_url)
        rm.start()
        t0 = time.perf_counter()
        try:
            pid = comfyui_client.post_prompt(srv.base_url, wf, client_id=rm.client_id)
            hist = comfyui_client.wait_for_result(srv.base_url, pid)
            png = comfyui_client.fetch_image(srv.base_url, hist)
            wall = time.perf_counter() - t0
            s = rm.summarize(wf)
            ip = out / f"{w}x{h}_{i:03d}.png"
            ip.write_bytes(png)
            rec = dict(
                i=i,
                w=w,
                h=h,
                prompt=p["id"],
                seed=seed,
                tiled=tiled,
                tile=tile,
                wall_s=round(wall, 4),
                dit_s=s.get("ksampler_s"),
                vae_s=s.get("vae_decode_s"),
                step_times_s=s.get("step_times_s"),
                image=str(ip),
                image_sha256=hashlib.sha256(png).hexdigest(),
                status="PASS",
            )
            del png
        except Exception as exc:  # noqa: BLE001
            rec = dict(i=i, w=w, h=h, prompt=p["id"], seed=seed, status="FAIL", error=repr(exc))
        finally:
            rm.stop()
            mon.end()
        rec["vram_peak_mb"] = round(mon.vram, 1)
        rec["vram_after_mb"] = vram_now()
        torch.cuda.empty_cache()
        recs.append(rec)
        print(json.dumps(rec), flush=True)
        with open(out / "SOAK_RECORDS.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    try:
        lab_env.check_server_linux(srv.base_url)
        for i in range(args.n1024):
            one(i, 1024, 1024, False, 512)
        for i in range(args.n2048):
            one(1000 + i, 2048, 2048, True, args.tile2048)
    finally:
        srv.stop()
    free_end = vram_now()
    summary = dict(
        n1024=args.n1024,
        n2048=args.n2048,
        pass_1024=sum(1 for r in recs if r["w"] == 1024 and r["status"] == "PASS"),
        pass_2048=sum(1 for r in recs if r["w"] == 2048 and r["status"] == "PASS"),
        fail=sum(1 for r in recs if r["status"] != "PASS"),
        vram_free_start_mb=free_start,
        vram_free_end_mb=free_end,
        vram_peak_mb=max((r.get("vram_peak_mb") or 0) for r in recs),
    )
    (out / "SOAK_SUMMARY.json").write_text(json.dumps(summary, indent=1))
    print("SOAK_DONE", json.dumps(summary))


if __name__ == "__main__":
    main()
