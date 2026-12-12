#!/usr/bin/env python3
"""FAC05 — FA02 GPU smoke: official Triton AMD FlashAttention-2 (Dao-AILab
flash-attention 2.8.4 triton backend + AITER dao_ai kernels, gfx1100 branch).
Numerics vs fp32 chunked reference + determinism + 10w/30t timing on BDU, UPL smoke.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "missions" / "QIR-A7-F0" / "benchmarks"))
from qaf_common import materialize, fp32_ref_chunked, bench, stats, free_mib, ts  # noqa: E402

sys.path.insert(0, str(Path.home() / "qir/a7_fa2/fa2_site"))
torch.cuda.init()
from flash_attn.flash_attn_interface import flash_attn_gpu  # noqa: E402
import flash_attn  # noqa: E402, F401

OUT = {"ts": ts(), "flash_attn": flash_attn.__version__,
       "gpu_module": flash_attn_gpu.__name__}
H, dev = 32, "cuda"

wp = "BDU1024"
q, k, v, (B, H_, D, Q, KV) = materialize(wp)
# dao_ai fwd expects BSHD layout (batch, seqlen, heads, dim) — the product
# layout (1,N,H*D) viewed as (1,N,H,D) is already exactly that, zero-copy.
qh = q.view(1, Q, H, D).contiguous().to(dev)
kh = k.view(1, KV, H, D).contiguous().to(dev)
vh = v.view(1, KV, H, D).contiguous().to(dev)
OUT["shape"] = {"B": B, "H": H, "D": D, "Q": Q, "KV": KV, "layout": "bshd"}

def run():
    out, _lse, _S, _rng = flash_attn_gpu.fwd(
        qh, kh, vh, None, None, 0.0, D ** -0.5, False, -1, -1, 0.0, False)
    return out

t0 = time.time()
try:
    o1 = run(); torch.cuda.synchronize()
    OUT["first_run_s"] = round(time.time() - t0, 2)
    OUT["out_dtype"], OUT["out_shape"] = str(o1.dtype), list(o1.shape)
    o2 = run(); torch.cuda.synchronize()
    OUT["deterministic_bitwise"] = bool((o1.view(torch.int16) == o2.view(torch.int16)).all().item())
    ref = fp32_ref_chunked(qh.permute(0, 2, 1, 3), kh.permute(0, 2, 1, 3), vh.permute(0, 2, 1, 3))
    d = o1.float().permute(0, 2, 1, 3) - ref
    OUT["rel_l2"] = float(d.norm() / ref.norm())
    OUT["max_abs"] = float(d.abs().max())
    OUT["cosine"] = float(torch.nn.functional.cosine_similarity(
        o1.float().flatten().unsqueeze(0), ref.flatten().unsqueeze(0)))
    OUT["nan_inf"] = int((~torch.isfinite(o1)).sum())
    del ref, d; torch.cuda.empty_cache()
    samples = bench(run, warmup=10, iters=30)
    OUT["timing_ms_bdu_operator"] = stats(samples)
    # UPL smoke
    q2, k2, v2, _ = materialize("UPL1920")
    Q2, KV2 = q2.shape[1], k2.shape[1]
    q2h = q2.view(1, Q2, H, D).contiguous().to(dev)
    k2h = k2.view(1, KV2, H, D).contiguous().to(dev)
    v2h = v2.view(1, KV2, H, D).contiguous().to(dev)
    o_u, *_ = flash_attn_gpu.fwd(q2h, k2h, v2h, None, None, 0.0, D ** -0.5, False, -1, -1, 0.0, False)
    torch.cuda.synchronize()
    ref2 = fp32_ref_chunked(q2h.permute(0, 2, 1, 3), k2h.permute(0, 2, 1, 3), v2h.permute(0, 2, 1, 3))
    d2 = o_u.float().permute(0, 2, 1, 3) - ref2
    OUT["upl_smoke"] = {"rel_l2": float(d2.norm() / ref2.norm()),
                        "nan_inf": int((~torch.isfinite(o_u)).sum())}
    del ref2, d2, o_u, q2h, k2h, v2h; torch.cuda.empty_cache()
except Exception as e:  # noqa: BLE001
    OUT["run"] = f"FAIL: {type(e).__name__}: {e}"[:800]
OUT["free_mib_end"] = free_mib()
print(json.dumps(OUT, indent=1, ensure_ascii=False))
