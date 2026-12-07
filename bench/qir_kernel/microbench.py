"""QIR-KERNEL-1.0 GPU microbenchmarks (real gfx1100, HIP events, no mocks).

Run:  /opt/work/venv/bin/python -m bench.qir_kernel.microbench --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch


def _sync():
    torch.cuda.synchronize()


def timed(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    _sync()
    vals = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        _sync()
        vals.append(s.elapsed_time(e))
    vals.sort()
    med = statistics.median(vals)
    return {
        "median_ms": round(med, 4),
        "p05_ms": round(vals[max(0, int(0.05 * len(vals)) - 1)], 4),
        "p95_ms": round(vals[min(len(vals) - 1, int(0.95 * len(vals)))], 4),
        "cv_pct": round(100 * statistics.pstdev(vals) / med, 2) if med else None,
        "n": len(vals),
        "all_ms": [round(v, 4) for v in vals],
    }


def env_identity():
    p = torch.cuda.get_device_properties(0)
    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_name": torch.cuda.get_device_name(0),
        "gfx": getattr(p, "gcnArchName", None),
        "total_memory_mb": round(p.total_memory / 2**20),
        "cuda_cores": p.multi_processor_count,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "python": platform.python_version(),
        "rocminfo_gfx": os.popen("rocminfo | grep -m1 -o 'gfx[0-9a-z]*'").read().strip(),
    }


def bench_bandwidth(shape_mb=1024):
    n = shape_mb * 2**20 // 2
    a = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    b = torch.empty_like(a)
    a.normal_()
    r = timed(lambda a=a, b=b: b.copy_(a), warmup=5, iters=20)
    r["logical_gbps"] = round(2 * a.numel() * 2 / (r["median_ms"] / 1e3) / 1e9, 1)
    del a, b
    torch.cuda.empty_cache()
    return r


def bench_linear(x, w):
    return timed(lambda: torch.nn.functional.linear(x, w))


def bench_int8_linear(x, qt):
    return timed(lambda: torch.nn.functional.linear(x, qt))


def gemm_suite(resolution, outdir, warmup=10, iters=30):
    from comfy_kitchen.tensor import QuantizedTensor
    m_img = {1024: 4096, 2048: 16384}[resolution]
    m_txt = 400
    M = m_img + m_txt
    dim = 4096
    hidden = dim * 3
    ctx = dim * 4
    res = {"resolution": resolution, "M": M, "M_img": m_img, "M_txt": m_txt,
           "K_dim": dim, "hidden": hidden, "text_in": ctx, "env": env_identity(),
           "shapes": {}}
    torch.manual_seed(0)
    for name, parts in {
        "qkv_separate": [(dim, dim)] * 3,
        "qkv_fused": [(dim, 3 * dim)],
        "attn_out": [(dim, dim)],
        "mlp_gate_up": [(dim, 2 * hidden)],
        "mlp_down": [(hidden, dim)],
        "txt_in": [(ctx, dim)],
        "img_in": [(64, dim)],
    }.items():
        for n, k in parts:
            x = torch.randn(M, k, device="cuda", dtype=torch.bfloat16) * 0.1
            w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.1
            t = bench_linear(x, w)
            flops = 2 * M * k * n
            t["tflops"] = round(flops / (t["median_ms"] / 1e3) / 1e12, 2)
            t["shape"] = [M, k, n]
            res["shapes"][f"{name}_{n}x{k}"] = t
            # INT8 ConvRot (the real Comfy checkpoint format for the fast path)
            qt = QuantizedTensor.from_float(
                w, "TensorWiseINT8Layout", is_weight=True, per_channel=True,
                convrot=True, convrot_groupsize=256)
            ti = bench_int8_linear(x, qt)
            ti["tflops"] = round(flops / (ti["median_ms"] / 1e3) / 1e12, 2)
            ti["shape"] = [M, k, n]
            ti["weight_bytes"] = qt.nbytes
            ti["x_bytes"] = x.numel() * x.element_size()
            ti["warm_pct"] = round((ti["p95_ms"] - ti["p05_ms"]) / ti["median_ms"] * 100, 1)
            res["shapes"][f"{name}_{n}x{k}_int8"] = ti
            del x, w, qt
            torch.cuda.empty_cache()
    out = Path(outdir) / f"gemm_{resolution}.json"
    out.write_text(json.dumps(res, indent=2))
    print(out)
    return res


def attention_suite(outdir, warmup=10, iters=30):
    from comfy_kitchen import sol_attn_is_available
    heads, d = 32, 128
    stxt = 400
    res = {"env": env_identity(), "heads": heads, "dim_head": d, "text_len": stxt,
           "ck_sol_available": bool(sol_attn_is_available(torch.device("cuda"))),
           "shapes": {}}
    for res_tag, simg in (("1024", 4096), ("2048", 16384)):
        joint = simg + stxt
        for name, qlen, klen, causal in (
            ("text_causal", stxt, stxt, True),
            ("image_joint_full", simg, joint, False),
        ):
            q = torch.randn(1, heads, qlen, d, device="cuda", dtype=torch.bfloat16) * 0.2
            k = torch.randn(1, heads, klen, d, device="cuda", dtype=torch.bfloat16) * 0.2
            v = torch.randn(1, heads, klen, d, device="cuda", dtype=torch.bfloat16) * 0.2
            t = timed(lambda q=q, k=k, v=v: torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=causal), warmup=warmup, iters=iters)
            flops = 2 * 2 * heads * qlen * klen * d
            t["tflops"] = round(flops / (t["median_ms"] / 1e3) / 1e12, 2)
            t["shape"] = [1, heads, qlen, klen, causal]
            res["shapes"][f"{res_tag}_{name}"] = t
            del q, k, v
            torch.cuda.empty_cache()
    out = Path(outdir) / "attention.json"
    out.write_text(json.dumps(res, indent=2))
    print(out)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--skip-attention", action="store_true")
    ap.add_argument("--bandwidth", action="store_true")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    ident = env_identity()
    (Path(args.out) / "identity.json").write_text(json.dumps(ident, indent=2))
    print(json.dumps(ident, indent=2))
    if args.bandwidth:
        r = bench_bandwidth()
        (Path(args.out) / "bandwidth.json").write_text(json.dumps(r, indent=2))
        print("bandwidth", r["logical_gbps"], "GB/s", r["median_ms"], "ms")
    gemm_suite(args.resolution, args.out, args.warmup, args.iters)
    if not args.skip_attention:
        attention_suite(args.out, args.warmup, args.iters)


if __name__ == "__main__":
    main()
