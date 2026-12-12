#!/usr/bin/env python3
"""FAC14 Track T for FA05 — pre-registered bounded Br/Bc sweep.

Tuning shapes are NEIGHBOURS of the frozen workpoints (same scale, different
values; not the frozen qualification points): T1=(4064,4288), T2=(16640,18432).
Search space (5 configs) x 2 shapes x (5 warmup + 15 timed). Winner config is
recorded for the Track-T stat series; FA05 sources untouched.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "QIR-A7-F0" / "benchmarks"))
from qaf_common import bench, stats, free_mib, ts  # noqa: E402
import fac_backends  # noqa: E402

H = 32
ext = fac_backends.load_fa05()
SHAPES = {"T1_small": (4064, 4288), "T2_large": (16640, 18432)}
CONFIGS = [(64, 128), (128, 128), (32, 128), (64, 64), (128, 64)]
OUT = {"ts": ts(), "configs": [list(c) for c in CONFIGS], "shapes": SHAPES, "results": {}}

dev = "cuda"
for sname, (Q, KV) in SHAPES.items():
    g = torch.Generator(device="cpu").manual_seed(99)
    q = torch.randn(1, Q, H * 128, generator=g).to(torch.bfloat16).to(dev)
    k = torch.randn(1, KV, H * 128, generator=g).to(torch.bfloat16).to(dev)
    v = torch.randn(1, KV, H * 128, generator=g).to(torch.bfloat16).to(dev)
    OUT["results"][sname] = {}
    for Br, Bc in CONFIGS:
        def run():
            Q_, KV_ = q.shape[1], k.shape[1]
            return ext.forward(q.view(1, Q_, H, 128), k.view(1, KV_, H, 128), v.view(1, KV_, H, 128),
                               Br, Bc, False, 128 ** -0.5, True)[0]
        try:
            o = run(); torch.cuda.synchronize()
            finite = bool(torch.isfinite(o).all().item())
            samples = bench(run, warmup=5, iters=15)
            OUT["results"][sname][f"Br{Br}_Bc{Bc}"] = {"p50": stats(samples)["p50"], "finite": finite}
        except Exception as e:  # noqa: BLE001
            OUT["results"][sname][f"Br{Br}_Bc{Bc}"] = f"FAIL {e}"[:200]
        print(sname, Br, Bc, OUT["results"][sname][f"Br{Br}_Bc{Bc}"], flush=True)
    del q, k, v
    torch.cuda.empty_cache()

best = {}
for sname, res in OUT["results"].items():
    ok = {k: v["p50"] for k, v in res.items() if isinstance(v, dict) and v.get("finite")}
    if ok:
        b = min(ok, key=ok.get)
        best[sname] = {"config": b, "p50": ok[b], "all": ok}
OUT["best"] = best
OUT["free_mib_end"] = free_mib()
print(json.dumps(OUT, indent=1, ensure_ascii=False))
