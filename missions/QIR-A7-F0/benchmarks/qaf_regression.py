#!/usr/bin/env python3
"""QAF26 — regression & shape-boundary probes (bounded, microbenchmark domain).

1. short-sequence degradation: Q in {256,512,1024,2048} (KV=Q+244): A7 STRICT/PERF vs R0
2. non-contiguous D-dim input: kernel wrapper must reject (guard), dispatcher fallback OK
3. extreme-value numerics sanity (mixed magnitudes / +/-large)
4. tail blocks: KV%64 in {0,1,63} correctness vs fp32 chunked reference
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qaf_common import run_r0, run_a7, bench, stats, append, fp32_ref_chunked, to_head_layout, numeric_report, ts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    H, D = 32, 128
    fails = 0

    # 1) short-sequence degradation probe
    for Q in [256, 512, 1024, 2048]:
        KV = Q + 244
        g = torch.Generator(device="cpu").manual_seed(20261212 + Q)
        q = torch.randn(1, Q, H * D, generator=g).bfloat16().cuda()
        k = torch.randn(1, KV, H * D, generator=g).bfloat16().cuda()
        v = torch.randn(1, KV, H * D, generator=g).bfloat16().cuda()
        row = {"rec": "short_seq", "Q": Q, "KV": KV}
        for name, fn in [("r0", lambda: run_r0(q, k, v, H)[0]),
                         ("strict", lambda: run_a7(q, k, v, H, "T4")),
                         ("perf", lambda: run_a7(q, k, v, H, "T7"))]:
            s = stats(bench(lambda: fn(), warmup=10, iters=30))
            row[name] = {"p50": s["p50"], "mean": s["mean"]}
            if name != "r0":
                row[f"speedup_vs_r0_{name}"] = round(row["r0"]["p50"] / row[name]["p50"], 4)
        append(a.out, {**row, "ts": ts()})
        if row["speedup_vs_r0_strict"] < 0.95:
            fails += 1
            append(a.out, {"rec": "REGRESSION_FLAG", "Q": Q, "why": "strict p50 slower than r0 by >5%", "ts": ts()})
        del q, k, v
        torch.cuda.empty_cache()

    # 2) non-contiguous D input must be rejected by the kernel wrapper (layout guard)
    Q, KV = 1024, 1268
    g = torch.Generator(device="cpu").manual_seed(99)
    qh = torch.randn(1, H, Q, D, generator=g).bfloat16().cuda().transpose(2, 3)  # D non-contiguous
    kh = torch.randn(1, H, KV, D, generator=g).bfloat16().cuda()
    vh = torch.randn(1, H, KV, D, generator=g).bfloat16().cuda()
    rejected = False
    try:
        from triton_fa_factorial import fa_factorial
        fa_factorial(qh, kh, vh, use_exp2=False, mask_elim=False, num_stages=3)
    except AssertionError:
        rejected = True
    append(a.out, {"rec": "noncontig_guard", "rejected": rejected, "ts": ts()})
    fails += 0 if rejected else 1

    # 3) extreme-value numerics sanity
    q = torch.randn(1, 512, H * D, generator=torch.Generator().manual_seed(7)).bfloat16()
    q[0, :256] *= 8.0   # large magnitudes
    q[0, 256:] *= 0.02  # tiny magnitudes
    k = torch.randn(1, 756, H * D, generator=torch.Generator().manual_seed(8)).bfloat16()
    k[0, ::3] *= 6.0
    v = torch.randn(1, 756, H * D, generator=torch.Generator().manual_seed(9)).bfloat16()
    qc, kc, vc = q.cuda(), k.cuda(), v.cuda()
    qh = qc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
    kh = kc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
    vh = vc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
    ref = fp32_ref_chunked(qh, kh, vh)
    for cell in ["T4", "T7"]:
        rep = numeric_report(to_head_layout(run_a7(qc, kc, vc, H, cell), H), ref)
        ok = rep["nan_inf"] == 0 and rep["rel_l2"] < 0.01 and rep["cosine"] > 0.999
        append(a.out, {"rec": "extreme_numeric", "cell": cell, **rep, "ok": ok, "ts": ts()})
        fails += 0 if ok else 1
    del ref, qc, kc, vc, qh, kh, vh
    torch.cuda.empty_cache()

    # 4) tail blocks KV%64 in {0,1,63}
    for kv_mod, KV in [(0, 1024), (1, 1025), (63, 1087)]:
        Q = 512
        g = torch.Generator(device="cpu").manual_seed(kv_mod + 11)
        q = torch.randn(1, Q, H * D, generator=g).bfloat16().cuda()
        k = torch.randn(1, KV, H * D, generator=g).bfloat16().cuda()
        v = torch.randn(1, KV, H * D, generator=g).bfloat16().cuda()
        qh = q.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
        kh = k.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
        vh = v.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
        ref = fp32_ref_chunked(qh, kh, vh)
        for cell in ["T4", "T7"]:
            rep = numeric_report(to_head_layout(run_a7(q, k, v, H, cell), H), ref)
            ok = rep["nan_inf"] == 0 and rep["rel_l2"] < 5e-3
            append(a.out, {"rec": "tail_numeric", "kv_mod": kv_mod, "KV": KV, "cell": cell,
                           "rel_l2": rep["rel_l2"], "nan_inf": rep["nan_inf"], "ok": ok, "ts": ts()})
            fails += 0 if ok else 1
        del ref, q, k, v, qh, kh, vh
        torch.cuda.empty_cache()

    append(a.out, {"rec": "regression_summary", "fails": fails, "ts": ts()})
    print("REGRESSION_OK fails=", fails)
    sys.exit(0 if fails == 0 else 1)

if __name__ == "__main__":
    main()
