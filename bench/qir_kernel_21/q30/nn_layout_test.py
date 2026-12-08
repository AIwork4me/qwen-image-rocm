#!/usr/bin/env python3
"""Q30 LT03: pre-transposed NN layout exactness/performance vs TN/QIR21."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

if os.environ.get("Q30_ALLOW_LEGACY_INVALID") != "1":
    sys.exit(
        "LEGACY_INVALID: nn_layout_test.py uses the retracted NN descriptor. "
        "Use cross_library.cpp with --preflight."
    )

import torch
from safetensors import safe_open

REPO = Path(__file__).resolve().parents[3]
PKG = REPO / "delivery" / "qir-kernel-2.1"
WEIGHTS = Path("/opt/work/models/diffusion_models/qwen_image_2.1_bf16.safetensors")
OUT = REPO / "bench" / "results" / "qir-kernel-2.1" / "q30-hipblaslt"
SHAPES = [
    ("qkv", 4096, 4096, 4096, "transformer_blocks.0.attn.to_q.weight"),
    ("gate", 4096, 24576, 4096, "transformer_blocks.0.img_mlp.gate_up.weight"),
    ("down", 4096, 4096, 12288, "transformer_blocks.0.img_mlp.out.weight"),
    ("gate12288", 12288, 24576, 4096, "transformer_blocks.0.img_mlp.gate_up.weight"),
]


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def bench(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(True)
        e = torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times), times


def main() -> int:
    import sys

    sys.path.insert(0, str(PKG))
    from src import gemm_dispatch

    rows = []
    for name, M, N, K, key in SHAPES:
        with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:
            w = f.get_tensor(key).to("cuda", torch.bfloat16).contiguous()
        if tuple(w.shape) != (N, K):
            continue
        g = torch.Generator(device="cuda").manual_seed(20261208)
        x = torch.randn((M, K), device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)
        tn = torch.mm(x, w.t())
        wt = w.t().contiguous()
        nn = torch.mm(x, wt)
        torch.cuda.synchronize()
        nn_bitwise = bool(torch.equal(nn, tn))
        st = gemm_dispatch.enable_exact_gemm(mode="on")
        if not st.enabled:
            raise RuntimeError(st.reason)
        exact = torch.mm(x, w.t())
        exact_bitwise = bool(torch.equal(exact, tn))
        ms_tn, _ = bench(lambda: torch.mm(x, w.t()))
        ms_nn, _ = bench(lambda: torch.mm(x, wt))
        ms_exact, _ = bench(lambda: torch.mm(x, w.t()))
        gemm_dispatch.rollback("nn_layout_test")
        rows.append(
            {
                "name": name,
                "M": M,
                "N": N,
                "K": K,
                "tn_stock_ms": ms_tn,
                "nn_prepacked_ms": ms_nn,
                "qir21_exact_tn_ms": ms_exact,
                "nn_bitwise_vs_tn": nn_bitwise,
                "qir21_exact_bitwise": exact_bitwise,
                "nn_speedup_vs_tn_stock": round(ms_tn / ms_nn, 4),
                "nn_speedup_vs_qir21_exact": round(ms_exact / ms_nn, 4),
                "weight_prepack_bytes": wt.numel() * 2,
                "tn_hash": sha(tn),
                "nn_hash": sha(nn),
                "exact_hash": sha(exact),
                "status": "EXACT_LAYOUT_CANDIDATE"
                if nn_bitwise and ms_nn < ms_exact
                else ("FASTER_BUT_NOT_BITWISE" if ms_nn < ms_exact else "NO_GAIN"),
            }
        )
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "TN_NN_LAYOUT_RESULTS.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
