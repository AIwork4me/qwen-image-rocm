#!/usr/bin/env python3
"""Create raw BF16 GEMM A/B/reference files for the Q30 C++ harness."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

WEIGHTS = Path("/opt/work/models/diffusion_models/qwen_image_2.1_bf16.safetensors")


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--weight-key", required=True)
    ap.add_argument("--layout", choices=["tn", "nn"], required=True)
    ap.add_argument("--activation", default="random")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--random-weight", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.random_weight:
        g = torch.Generator(device="cuda").manual_seed(args.seed + 1)
        w = torch.randn((args.N, args.K), device="cuda", dtype=torch.float32, generator=g).to(
            torch.bfloat16
        )
    else:
        from safetensors import safe_open

        with safe_open(args.weights, framework="pt", device="cpu") as f:
            w = f.get_tensor(args.weight_key)
        if tuple(w.shape) != (args.N, args.K):
            raise SystemExit(f"weight shape {tuple(w.shape)} != {(args.N, args.K)}")
        w = w.to("cuda", torch.bfloat16).contiguous()
    if args.activation == "random":
        g = torch.Generator(device="cuda").manual_seed(args.seed)
        x = torch.randn((args.M, args.K), device="cuda", dtype=torch.float32, generator=g).to(
            torch.bfloat16
        )
        source = "frozen_random"
    else:
        blob = torch.load(args.activation, map_location="cuda", weights_only=False)
        x = blob["x"] if isinstance(blob, dict) and "x" in blob else blob
        x = x.to("cuda", torch.bfloat16)
        if tuple(x.shape) != (args.M, args.K):
            raise SystemExit(f"activation shape {tuple(x.shape)} != {(args.M, args.K)}")
        source = f"real:{args.activation}"
    ref = torch.mm(x, w.t())
    torch.cuda.synchronize()
    x = x.contiguous()
    ref = ref.contiguous()
    b = w if args.layout == "tn" else w.t().contiguous()
    (out / "a.bin").write_bytes(x.view(torch.uint8).cpu().numpy().tobytes())
    (out / "b.bin").write_bytes(b.view(torch.uint8).cpu().numpy().tobytes())
    (out / "ref.bin").write_bytes(ref.view(torch.uint8).cpu().numpy().tobytes())
    expected_lengths = {
        "a.bin": args.M * args.K * 2,
        "b.bin": args.N * args.K * 2,
        "ref.bin": args.M * args.N * 2,
    }
    for name, want in expected_lengths.items():
        got = (out / name).stat().st_size
        if got != want:
            raise SystemExit(f"{name} length {got} != expected {want}")
    meta = {
        "M": args.M,
        "N": args.N,
        "K": args.K,
        "layout": args.layout,
        "activation": source,
        "seed": args.seed,
        "weight_key": args.weight_key,
        "reference_identity": "torch.mm_bf16_product_path",
        "reference_scope": "torch_mm_on_gpu_rocm",
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "weight_sha256": hashlib.sha256(
            w.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest(),
        "ref_sha256": hashlib.sha256(ref.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
        "files": {
            "a.bin": sha_file(out / "a.bin"),
            "b.bin": sha_file(out / "b.bin"),
            "ref.bin": sha_file(out / "ref.bin"),
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
