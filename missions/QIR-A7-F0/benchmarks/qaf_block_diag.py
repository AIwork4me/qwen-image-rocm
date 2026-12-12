#!/usr/bin/env python3
"""E0036 — minimal block-replay crash diagnostic (post E0032 aperture violation).

BDU1024 only. Step-by-step forward with explicit prints + synchronize between
stages so the exact faulting stage is identifiable from stdout. Single pass per
backend (r0 -> strict -> perf), no perf timing, bounded memory.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qaf_common import run_r0, run_a7, append, ts
from qaf_block import block0_weights, make_mod, modnorm, rms_qk, block_forward, attn_subgraph

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/qaf_diag.jsonl"

def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    torch.cuda.synchronize()

step("load weights")
w, wb = block0_weights()
step(f"weights ok {wb}B")
Q, KV, H, D = 4096, 4340, 32, 128
prefix = KV - Q
mod = make_mod(20261212)
step("mod ok")
g = torch.Generator(device="cpu").manual_seed(20261212 + Q)
x0 = (torch.randn(1, KV, 4096, generator=g)).to(torch.bfloat16).cuda()
step("x0 ok")

# stage-by-stage manual forward, r0 backend
h1 = modnorm(x0, mod[0], prefix); step("modnorm ok")
q = h1[:, prefix:] @ w["attn.to_q.weight"].T; step("to_q ok")
k = h1 @ w["attn.to_k.weight"].T; step("to_k ok")
v = h1 @ w["attn.to_v.weight"].T; step("to_v ok")
qn = rms_qk(q.view(1, -1, H, D), w["attn.norm_q.weight"]); step("rms_q ok")
kn = rms_qk(k.view(1, -1, H, D), w["attn.norm_k.weight"]); step("rms_k ok")
qf = qn.reshape(1, -1, H * D)
step("enter r0 core")
core, meta = run_r0(qf, kn.reshape(1, -1, H * D), v, H)
step(f"r0 core ok {meta}")
ao = core @ w["attn.to_out.0.weight"].T; step("to_out ok")
x = x0.clone()
x[:, prefix:] = x[:, prefix:] + mod[1] * ao; step("residual1 ok")
h2 = modnorm(x[:, prefix:], mod[2], 0); step("modnorm2 ok")
gu = h2 @ w["img_mlp.gate_up.weight"].T; step("gate_up ok")
gate, up = gu.chunk(2, dim=-1)
mlp = (F.silu(gate.float()).to(torch.bfloat16) * up) @ w["img_mlp.out.weight"].T; step("mlp ok")
x[:, prefix:] = x[:, prefix:] + mod[3] * mlp; step("residual2 ok")
append(OUT, {"rec": "diag_full_r0_block", "ok": True, "nan": int((~torch.isfinite(x.float())).sum()), "ts": ts()})
del core, ao, gu, gate, up, mlp, q, k, v, qn, kn, qf, h1, h2
torch.cuda.empty_cache()
step("=== r0 FULL BLOCK OK, now strict kernel inside block ===")

for cell, name in [("T4", "strict"), ("T7", "perf")]:
    o = block_forward(x0, mod, prefix, w, name)
    step(f"{name} full block ok nan={int((~torch.isfinite(o.float())).sum())}")
    append(OUT, {"rec": "diag_block", "backend": name, "ok": True, "ts": ts()})
    del o
    torch.cuda.empty_cache()

# one perf timing each (the stage where E0032 spent 35s)
from qaf_common import bench
for name in ["r0", "strict", "perf"]:
    s = bench(lambda: block_forward(x0, mod, prefix, w, name), warmup=2, iters=3)
    step(f"perf {name} ok samples={s}")
    append(OUT, {"rec": "diag_perf", "backend": name, "samples": s, "ts": ts()})

step("DIAG_ALL_OK")
print("DIAG_ALL_OK")
