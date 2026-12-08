#!/usr/bin/env python3
"""Mixed-request soak on the qualified exact-GEMM path.

Cycles prompts, seeds and resolutions through one fresh ComfyUI server, records
every request in JSONL (failures included), and writes a summary.  This is a
bounded soak; it is not the 16-hour product stability gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
REPO = PKG.parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(PKG))

from bench import comfyui_client  # noqa: E402
from bench.linux_w7900 import lab_env  # noqa: E402
from bench.linux_w7900.server import ComfyServer  # noqa: E402

COND = {
    "p1-zh-scene": REPO
    / "delivery"
    / "qir-kernel-2.0"
    / "evidence"
    / "frozen_conditioning"
    / "p1-zh-scene.pt",
    "p2-en-scene": REPO
    / "delivery"
    / "qir-kernel-2.0"
    / "evidence"
    / "frozen_conditioning"
    / "p2-en-scene.pt",
    "p3-poster-text": REPO
    / "delivery"
    / "qir-kernel-2.0"
    / "evidence"
    / "frozen_conditioning"
    / "p3-poster-text.pt",
}


class Monitor:
    def __init__(self):
        self.stop = threading.Event()
        self.peak_mb = 0.0
        self.thread = None

    def _loop(self):
        while not self.stop.is_set():
            try:
                r = subprocess.run(
                    ["rocm-smi", "--showmeminfo", "vram", "--csv", "--loglevel", "error"],
                    capture_output=True,
                    text=True,
                    timeout=4,
                )
                lines = [x for x in r.stdout.splitlines() if x.strip()]
                if len(lines) >= 2:
                    row = [c.strip() for c in lines[1].split(",")]
                    self.peak_mb = max(self.peak_mb, int(row[-1]) / 2**20)
            except Exception:  # noqa: BLE001
                pass
            self.stop.wait(0.5)

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop_and_get(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=3)
        return self.peak_mb


def build_workflow(prompt_id: str, width: int, height: int, steps: int, seed: int) -> dict:
    prompts = json.loads((REPO / "bench" / "prompts.json").read_text())
    pmap = {p["id"]: p for p in prompts["prompts"]}
    p = pmap[prompt_id]
    wf = comfyui_client.build_workflow(
        unet="qwen_image_2.1_bf16.safetensors",
        clip="qwen3vl_8b_bf16.safetensors",
        vae="qwen_image_2.1_vae_bf16.safetensors",
        prompt=p["prompt"],
        negative=p.get("negative_prompt", ""),
        width=width,
        height=height,
        steps=steps,
        seed=seed,
        sampler="euler",
        scheduler="simple",
        cfg=1.0,
        tiled_vae=False,
        vae_tile_size=512,
        vae_overlap=64,
    )
    for node in wf.values():
        if node["class_type"] == "CLIPTextEncode":
            node["class_type"] = "QIRCondLoader"
            node["inputs"] = {"cond_path": str(COND[prompt_id])}
    return wf


def schedule(n: int) -> list[dict]:
    prompts = ["p1-zh-scene", "p2-en-scene", "p3-poster-text"]
    seeds = [
        42,
        1337,
        20261030,
        7,
        11,
        23,
        99,
        123,
        777,
        2024,
        5,
        17,
        31,
        43,
        57,
        71,
        89,
        101,
        137,
        149,
        211,
        223,
        307,
        401,
        503,
        601,
        701,
        809,
        907,
        1009,
    ]
    # Mostly 1024; periodic larger resolutions exercise shape switches.
    res = [(1024, 1024)] * 24 + [(1536, 1152)] * 4 + [(1920, 1088)] * 2
    out = []
    for i in range(n):
        w, h = res[i % len(res)]
        out.append(
            {
                "prompt": prompts[i % 3],
                "seed": seeds[i % len(seeds)],
                "width": w,
                "height": h,
                "steps": 24,
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8240)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = PKG / "configs" / "gemm_exact_w7900_linux.csv"
    env = dict(os.environ)
    env.update(
        {
            "PYTORCH_TUNABLEOP_ENABLED": "1",
            "PYTORCH_TUNABLEOP_TUNING": "0",
            "PYTORCH_TUNABLEOP_FILENAME": str(csv_path),
            "QIR20_EXACT_GEMM": "on",
        }
    )
    server = ComfyServer(port=a.port, log_path=out / "server.log", env_vars=env)
    server.start()
    lab_env.check_server_linux(server.base_url)
    ledger = []
    failures = 0
    try:
        for i, job in enumerate(schedule(a.requests)):
            wf = build_workflow(
                job["prompt"], job["width"], job["height"], job["steps"], job["seed"]
            )
            mon = Monitor()
            mon.start()
            rm = comfyui_client.RunMonitor(server.base_url)
            rm.start()
            t0 = time.perf_counter()
            status = "PASS"
            err = None
            try:
                pid = comfyui_client.post_prompt(server.base_url, wf, client_id=rm.client_id)
                hist = comfyui_client.wait_for_result(server.base_url, pid)
                png = comfyui_client.fetch_image(server.base_url, hist)
                (out / f"img_{i:03d}.png").write_bytes(png)
                sha = hashlib.sha256(png).hexdigest()
            except Exception as exc:  # noqa: BLE001
                failures += 1
                status = "FAIL"
                err = str(exc)
                sha = None
            finally:
                wall = time.perf_counter() - t0
                peak = mon.stop_and_get()
                summary = rm.summarize(wf) if status == "PASS" else {}
                rm.stop()
            row = {
                "index": i,
                "status": status,
                "error": err,
                "wall_s": round(wall, 3),
                "peak_vram_mb": round(peak, 1),
                "image_sha256": sha,
                "prompt": job["prompt"],
                "seed": job["seed"],
                "width": job["width"],
                "height": job["height"],
                "steps": job["steps"],
                "ksampler_s": summary.get("ksampler_s"),
                "vae_decode_s": summary.get("vae_decode_s"),
            }
            ledger.append(row)
            print(json.dumps(row), flush=True)
    finally:
        server.stop()
    with (out / "MIXED_QUEUE_LEDGER.jsonl").open("w") as fh:
        for row in ledger:
            fh.write(json.dumps(row) + "\n")
    walls = [r["wall_s"] for r in ledger if r["status"] == "PASS"]
    summary = {
        "requests": len(ledger),
        "failures": failures,
        "peak_vram_mb": max(r["peak_vram_mb"] for r in ledger),
        "wall_p50_s": statistics.median(walls) if walls else None,
        "wall_p95_s": sorted(walls)[int(0.95 * (len(walls) - 1))] if walls else None,
        "status": "PASS" if failures == 0 else "FAIL",
        "scope": "bounded mixed queue; not the 16h product long-window gate",
    }
    (out / "STABILITY_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
