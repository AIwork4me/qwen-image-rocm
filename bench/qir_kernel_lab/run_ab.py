"""Contract-B A/B runner: frozen conditioning -> GPU DiT -> VAE -> PNG.

No tracing. Per-generation step timings come from the ComfyUI sampler node;
the runner samples VRAM/GPU utilisation out-of-band. Designed for interleaved
baseline/candidate rounds with fresh server processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(REPO))

from bench import comfyui_client  # noqa: E402
from bench.linux_w7900 import lab_env  # noqa: E402
from bench.linux_w7900.server import ComfyServer  # noqa: E402


class Monitor:
    def __init__(self, base_url):
        self.base_url = base_url
        self.stop = threading.Event()
        self.vram = 0.0
        self.gpu = []
        self.thread = None

    def _loop(self):
        while not self.stop.is_set():
            try:
                stats = requests.get(f"{self.base_url}/system_stats", timeout=3).json()
                for d in stats.get("devices", []):
                    if "AMD" in (d.get("name") or ""):
                        used = (d.get("vram_total", 0) - d.get("vram_free", 0)) / 2**20
                        self.vram = max(self.vram, used)
            except Exception:
                pass
            try:
                r = subprocess.run(
                    ["rocm-smi", "--showmeminfo", "vram", "--csv", "--loglevel", "error"],
                    capture_output=True,
                    text=True,
                    timeout=4,
                )
                lines = [line for line in r.stdout.splitlines() if line.strip()]
                if len(lines) >= 2:
                    row = [c.strip() for c in lines[1].split(",")]
                    used = int(row[-1]) / 2**20
                    self.vram = max(self.vram, used)
            except Exception:
                pass
            self.stop.wait(0.5)

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def end(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=3)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_wf(args):
    prompts = json.loads((REPO / "bench" / "prompts.json").read_text())
    pmap = {p["id"]: p for p in prompts["prompts"]}
    p = pmap[args.prompt]
    wf = comfyui_client.build_workflow(
        unet=args.unet,
        clip=args.clip,
        vae=args.vae,
        prompt=p["prompt"],
        negative=p["negative_prompt"],
        width=args.width,
        height=args.height,
        steps=args.steps,
        seed=args.seed,
        sampler=args.sampler,
        scheduler=args.scheduler,
        cfg=args.cfg,
        tiled_vae=args.tiled_vae,
        vae_tile_size=args.vae_tile,
        vae_overlap=args.vae_overlap,
    )
    for node in wf.values():
        if node["class_type"] == "CLIPTextEncode":
            node["class_type"] = "QIRCondLoader"
            node["inputs"] = {"cond_path": args.cond_path}
    return wf


def run_arm(args, label, out_dir, rounds, port):
    env_vars = dict(os.environ)
    for kv in args.env:
        k, _, v = kv.partition("=")
        env_vars[k] = v
    out_dir.mkdir(parents=True, exist_ok=True)
    server = ComfyServer(
        port=port,
        log_path=out_dir / f"server_{label}.log",
        env_vars=env_vars,
        sdp_mode=args.sdp_mode,
        server_flags=args.server_flag,
    )
    rec = {
        "label": label,
        "env": {k: env_vars.get(k) for k in ("QIR_GEMM11", "QIR_GEMM11_CFG", "QIR_FUSE_QKV")},
        "rounds": [],
    }
    server.start()
    rec["server_boot_s"] = round(server.boot_s or 0, 2)
    try:
        lab_env.check_server_linux(server.base_url)
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()] or [args.seed]
        wf = build_wf(args)
        comfyui_client.preflight_workflow(server.base_url, wf)
        for r in range(rounds + 1):  # round 0 warms the model with a distinct seed
            args.seed = seeds[(r - 1) % len(seeds)] if r > 0 else seeds[0] + 1000003
            wf = build_wf(args)
            mon = Monitor(server.base_url)
            mon.start()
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
                mon.end()
            p = out_dir / f"{label}_r{r}.png"
            p.write_bytes(png)
            s = rm.summarize(wf)
            ev = {
                "round": r,
                "wall_s": round(wall, 4),
                "vram_peak_mb": round(mon.vram, 1),
                "image": str(p),
                "image_sha256": hashlib.sha256(png).hexdigest(),
                "ksampler_s": s.get("ksampler_s"),
                "text_encode_s": s.get("text_encode_s"),
                "vae_decode_s": s.get("vae_decode_s"),
                "step_times_s": s.get("step_times_s"),
            }
            rec["rounds"].append(ev)
            print(json.dumps({"arm": label, **ev}), flush=True)
    finally:
        server.stop()
    (out_dir / f"record_{label}.json").write_text(json.dumps(rec, indent=1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--seeds", default="", help="comma seeds; overrides --seed and forces re-execution"
    )
    ap.add_argument("--prompt", default="p1-zh-scene")
    ap.add_argument("--cond-path", required=True)
    ap.add_argument("--unet", default="qwen_image_2.1_turbo_int8_convrot.safetensors")
    ap.add_argument("--clip", default="qwen3vl_8b_bf16.safetensors")
    ap.add_argument("--vae", default="qwen_image_2.1_vae_bf16.safetensors")
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--sdp-mode", default="none")
    ap.add_argument("--tiled-vae", action="store_true")
    ap.add_argument("--vae-tile", type=int, default=512)
    ap.add_argument("--vae-overlap", type=int, default=64)
    ap.add_argument("--server-flag", action="append", default=[])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--order", default="base,cand")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8192)
    ap.add_argument("--tag", default="ab")
    ap.add_argument("--labels", default="", help="comma list of label=ENV,ENV arms")
    args = ap.parse_args()
    # --labels: cand=QIR_GEMM11=1;base=QIR_GEMM11=0
    arms = []
    for spec in args.labels.split(";"):
        if not spec.strip():
            continue
        name, _, envs = spec.partition("=")
        arms.append((name, envs))
    global_env = list(args.env)
    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    allrec = {"tag": args.tag, "args": vars(args), "arms": {}}
    order = [x.strip() for x in args.order.split(",") if x.strip()]
    armmap = dict(arms)
    for lbl in order:
        args.env = global_env + ([x for x in armmap[lbl].split(",") if x] if lbl in armmap else [])
        allrec["arms"][lbl] = run_arm(args, lbl, out, args.rounds, args.port)
    (out / "record.json").write_text(json.dumps(allrec, indent=1))
    print("AB_DONE", out / "record.json")


if __name__ == "__main__":
    main()
