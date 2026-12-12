#!/usr/bin/env python3
"""E0037 — block-fault discriminator (post 3x aperture violations).

Isolates the fault trigger: block_forward with backend='r0' (never exercised in
E0036 diag, which passed strict/perf) vs 'strict'. 5 calls each, sync between
CALLS only (matching main's unsynced interior). Bounded ~60s.
"""
from __future__ import annotations
import sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qaf_common import append, ts
from qaf_block import block0_weights, make_mod, block_forward

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/qaf_e37.jsonl"

def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

w, wb = block0_weights()
step(f"weights {wb}B")
mod = make_mod(20261212)
Q, KV, prefix = 4096, 4340, 244
g = torch.Generator(device="cpu").manual_seed(20261212 + Q)
x0 = (torch.randn(1, KV, 4096, generator=g) * 1.0).to(torch.bfloat16).cuda()
step("x0 ready")

# Phase 1: r0 embedded in full block, unsynced interior, sync after each call
for i in range(5):
    o = block_forward(x0, mod, prefix, w, "r0")
    torch.cuda.synchronize()
    nan = int((~torch.isfinite(o.float())).sum())
    step(f"r0 call {i+1}/5 ok nan={nan}")
    append(OUT, {"rec": "r0_block_call", "i": i, "nan": nan, "ts": ts()})
    del o

# Phase 2: strict for contrast
for i in range(5):
    o = block_forward(x0, mod, prefix, w, "strict")
    torch.cuda.synchronize()
    nan = int((~torch.isfinite(o.float())).sum())
    step(f"strict call {i+1}/5 ok nan={nan}")
    append(OUT, {"rec": "strict_block_call", "i": i, "nan": nan, "ts": ts()})
    del o

step("DISCRIMINATOR_ALL_OK")
print("DISCRIMINATOR_ALL_OK")
