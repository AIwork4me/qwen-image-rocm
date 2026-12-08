#!/usr/bin/env python3
"""Run the frozen QIR-2.0 baseline / exact-GEMM A/B test with fresh servers.

This is a thin orchestrator around the repository lab runner
``bench/qir_kernel_lab/run_ab.py`` (the same runner used for the reported
evidence).  Each arm starts a fresh ComfyUI process; step timings come from
ComfyUI's own sampler events, and the exact arm enables the delivered CSV via
PyTorch TunableOp with tuning disabled.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
REPO = PKG.parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", default="p1-zh-scene")
    ap.add_argument(
        "--cond", default=str(PKG / "evidence" / "frozen_conditioning" / "p1-zh-scene.pt")
    )
    ap.add_argument("--unet", default="qwen_image_2.1_bf16.safetensors")
    ap.add_argument("--clip", default="qwen3vl_8b_bf16.safetensors")
    ap.add_argument("--vae", default="qwen_image_2.1_vae_bf16.safetensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8230)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    runner = REPO / "bench" / "qir_kernel_lab" / "run_ab.py"
    if not runner.exists():
        print(
            f"ERROR: lab runner not found at {runner}; run from the qwen-image-rocm repository",
            file=sys.stderr,
        )
        return 2
    csv_path = PKG / "configs" / "gemm_exact_w7900_linux.csv"
    exact_env = (
        "PYTORCH_TUNABLEOP_ENABLED=1,PYTORCH_TUNABLEOP_TUNING=0,"
        f"PYTORCH_TUNABLEOP_FILENAME={csv_path}"
    )
    cmd = [
        a.python,
        str(runner),
        "--width",
        str(a.width),
        "--height",
        str(a.height),
        "--steps",
        str(a.steps),
        "--seed",
        str(a.seed),
        "--prompt",
        a.prompt,
        "--cond-path",
        a.cond,
        "--unet",
        a.unet,
        "--clip",
        a.clip,
        "--vae",
        a.vae,
        "--rounds",
        str(a.rounds),
        "--order",
        "base,exact",
        "--labels",
        f"base=;exact={exact_env}",
        "--out",
        a.out,
        "--port",
        str(a.port),
        "--tag",
        Path(a.out).name,
    ]
    print(" ".join(cmd), flush=True)
    rc = subprocess.call(cmd)
    if rc != 0:
        return rc
    sb = PKG / "evidence" / "PERFORMANCE_SCOREBOARD.csv"
    res = f"{a.width}x{a.height}"
    subprocess.call(
        [
            sys.executable,
            str(HERE / "generate_scoreboard.py"),
            "--runs",
            f"{a.out}={res}:{a.steps}:{a.seed}",
            "--csv",
            str(sb),
        ]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
