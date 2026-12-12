#!/usr/bin/env python3
"""QIR-A7-F0 kernel-level stability soak (QAF30 surrogate, pre-registered <=8min).

Microbenchmark-domain only (death-domain ban in force): loop all 4 workpoints x
{STRICT, PERF} for ~7 minutes, record per-round p50, VRAM, NaN/Inf checks.
This is KERNEL-level stability evidence, explicitly NOT product-level stability
(no full model, no VAE, no E2E - those are BLOCKED_BY_HOST_HARDNESS).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qaf_common import (WORKPOINTS, materialize, run_a7, bench, append, free_mib, ts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=7.0)
    a = ap.parse_args()

    tensors = {}
    for wp in WORKPOINTS:
        q, k, v, _ = materialize(wp)
        tensors[wp] = (q.cuda(), k.cuda(), v.cuda())
    append(a.out, {"rec": "soak_begin", "minutes": a.minutes, "free": free_mib(), "ts": ts()})

    t_end = time.time() + a.minutes * 60
    rnd = 0
    nan_total = 0
    while time.time() < t_end:
        for wp in WORKPOINTS:
            q, k, v = tensors[wp]
            for cell in ["T4", "T7"]:
                samples = bench(lambda: run_a7(q, k, v, 32, cell), warmup=2, iters=5)
                o = run_a7(q, k, v, 32, cell)
                nan = int((~torch.isfinite(o.float())).sum())
                nan_total += nan
                append(a.out, {"rec": "soak_round", "round": rnd, "wp": wp, "cell": cell,
                               "p50": sorted(samples)[2], "min": min(samples),
                               "nan_inf": nan, "free": free_mib(), "ts": ts()})
                del o
        rnd += 1
    append(a.out, {"rec": "soak_end", "rounds": rnd, "nan_total": nan_total,
                   "free": free_mib(), "ts": ts()})
    print("SOAK_OK rounds=", rnd, "nan_total=", nan_total)

if __name__ == "__main__":
    main()
