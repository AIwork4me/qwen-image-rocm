"""Compare stock Conv3D vs guarded Conv2D VAE decode in separate processes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    verify = REPO / "bench" / "qir_kernel_21" / "vae_verify.py"
    stock = out / "stock.json"
    conv2d = out / "conv2d.json"
    receipt = out / "conv2d_receipts.jsonl"
    subprocess.run(
        [
            PY,
            str(verify),
            "--mode",
            "stock",
            "--latent",
            args.latent,
            "--out",
            str(stock),
            "--iters",
            str(args.iters),
        ],
        check=True,
    )
    subprocess.run(
        [
            PY,
            str(verify),
            "--mode",
            "conv2d",
            "--latent",
            args.latent,
            "--out",
            str(conv2d),
            "--iters",
            str(args.iters),
            "--receipt",
            str(receipt),
        ],
        check=True,
    )
    a = json.loads(stock.read_text())
    b = json.loads(conv2d.read_text())
    result = {
        "latent": args.latent,
        "latent_shape": a["latent_shape"],
        "stock_median_ms": a["decode_median_ms"],
        "conv2d_median_ms": b["decode_median_ms"],
        "speedup": round(a["decode_median_ms"] / b["decode_median_ms"], 4),
        "reduction_pct": round(
            100 * (a["decode_median_ms"] - b["decode_median_ms"]) / a["decode_median_ms"], 3
        ),
        "output_shape": a["output_shape"],
        "channels": a["output_shape"][-1],
        "alpha_present": a["output_shape"][-1] == 4,
        "float_output_bitwise": a["output_float_sha256"] == b["output_float_sha256"],
        "uint8_output_bitwise": a["output_uint8_sha256"] == b["output_uint8_sha256"],
        "decoder_stage_hashes_equal": a["stage_hashes"] == b["stage_hashes"],
        "stage_count": a["stage_count"],
        "stock_stage_hashes": a["stage_hashes"],
        "conv2d_stage_hashes": b["stage_hashes"],
        "stock_peak_alloc_bytes": a["peak_alloc_bytes"],
        "conv2d_peak_alloc_bytes": b["peak_alloc_bytes"],
        "stock_vram_sampled_peak_bytes": a["vram_sampled_peak_bytes"],
        "conv2d_vram_sampled_peak_bytes": b["vram_sampled_peak_bytes"],
        "conv2d_dispatch": b["vae_dispatch"],
        "conv2d_receipts": str(receipt),
    }
    (out / "VAE_FLOAT_OUTPUT_COMPARISON.json").write_text(json.dumps(result, indent=1))
    with open(out / "VAE_FLOAT_OUTPUT_COMPARISON.jsonl", "a") as f:
        f.write(json.dumps(result, sort_keys=True) + "\n")
    print(
        "VAE_COMPARE",
        result["float_output_bitwise"],
        result["decoder_stage_hashes_equal"],
        result["speedup"],
    )
    return 0 if result["float_output_bitwise"] else 6


if __name__ == "__main__":
    raise SystemExit(main())
