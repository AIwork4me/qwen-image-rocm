#!/usr/bin/env python3
"""Q30 LT04: BF16 fused QKV numerical and performance qualification."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

if os.environ.get("Q30_ALLOW_LEGACY_INVALID") != "1":
    sys.exit(
        "LEGACY_INVALID: fused_qkv.py drives the first Q30 harness. "
        "Use cross_library.cpp with --preflight for any new fused run."
    )

import torch
from safetensors import safe_open

REPO = Path(__file__).resolve().parents[3]
HARNESS = REPO / "bench" / "qir_kernel_21" / "q30" / "hipblaslt_exact"
OUT = REPO / "bench" / "results" / "qir-kernel-2.1" / "q30-hipblaslt"
WEIGHTS = Path("/opt/work/models/diffusion_models/qwen_image_2.1_bf16.safetensors")
CASE = Path("/work/qir21/q30/fused")
PY = "/opt/work/venv/bin/python"


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    CASE.mkdir(parents=True, exist_ok=True)
    keys = [
        "transformer_blocks.0.attn.to_q.weight",
        "transformer_blocks.0.attn.to_k.weight",
        "transformer_blocks.0.attn.to_v.weight",
    ]
    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:
        ws = [f.get_tensor(k) for k in keys]
    shapes = [tuple(w.shape) for w in ws]
    if len(set(shapes)) != 1:
        print(
            json.dumps(
                {"status": "NEGATIVE_RESULT", "reason": "Q/K/V shapes differ", "shapes": shapes}
            )
        )
        return 0
    N, K = shapes[0]
    M = 4096
    wq, wk, wv = [w.to("cuda", torch.bfloat16).contiguous() for w in ws]
    g = torch.Generator(device="cuda").manual_seed(20261208)
    x = torch.randn((M, K), device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)
    ref_sep = torch.cat([torch.mm(x, wq.t()), torch.mm(x, wk.t()), torch.mm(x, wv.t())], dim=1)
    t0 = torch.cuda.Event(True)
    t1 = torch.cuda.Event(True)
    t0.record()
    wf = torch.cat([wq, wk, wv], dim=0)
    t1.record()
    torch.cuda.synchronize()
    concat_ms = t0.elapsed_time(t1)
    fused_stock = torch.mm(x, wf.t())
    torch.cuda.synchronize()
    fused_stock_bitwise = bool(torch.equal(fused_stock, ref_sep))
    # Write a fused hipBLASLt case with ref = the three separate stock outputs
    (CASE / "a.bin").write_bytes(x.view(torch.uint8).cpu().numpy().tobytes())
    (CASE / "b.bin").write_bytes(wf.view(torch.uint8).cpu().numpy().tobytes())
    (CASE / "ref.bin").write_bytes(ref_sep.view(torch.uint8).cpu().numpy().tobytes())
    cmd = [
        str(HARNESS),
        "--mode",
        "tn",
        "--a",
        str(CASE / "a.bin"),
        "--b",
        str(CASE / "b.bin"),
        "--ref",
        str(CASE / "ref.bin"),
        "--out",
        str(CASE / "harness.json"),
        "--M",
        str(M),
        "--N",
        str(N * 3),
        "--K",
        str(K),
        "--max-algos",
        "128",
        "--workspace-mb",
        "512",
        "--rocblas-solution",
        "0",
        "--warmup",
        "5",
        "--iters",
        "20",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    data = json.loads((CASE / "harness.json").read_text())
    exact = [a for a in data["algorithms"] if a["bitwise"] and a["ran"]]
    timed = [a for a in exact if a["median_ms"] > 0]
    best = min(timed, key=lambda a: a["median_ms"]) if timed else None
    result = {
        "status": "RESEARCH_ONLY",
        "M": M,
        "N_single": N,
        "N_fused": N * 3,
        "K": K,
        "QKV_shapes": shapes,
        "fused_stock_bitwise_vs_separate": fused_stock_bitwise,
        "hipblaslt_exact_candidates": len(exact),
        "best_hipblaslt_fused_ms": best["median_ms"] if best else None,
        "best_kernel": best["kernel"] if best else None,
        "best_solution": best["solution"] if best else None,
        "concat_ms": concat_ms,
        "concat_bytes": wf.numel() * 2,
        "ref_sep_sha256": sha(ref_sep),
        "fused_stock_sha256": sha(fused_stock),
        "note": (
            "three separate EXACT rocBLAS baselines must be measured "
            "in the same session for a fair total"
        ),
    }
    (OUT / "BF16_FUSED_QKV_RESULTS.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
