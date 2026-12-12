#!/usr/bin/env python3
"""QIR-A7-F0 benchmark common layer.

Pre-registered protocol (missions/QIR-A7-F0/EXPERIMENT_PROTOCOL.md) implementation:
- 4 frozen product workpoints (D2 real shapes, fixed-seed synthetic values)
- backends: R0 = F0_PROXY_PUBLIC_SUBQUAD, A7 v1(T0)/STRICT(T4)/PERF(T7)
- product-layout in/out operator timing (layout overheads included)
- HIP-event per-iteration timing with explicit sync
"""
from __future__ import annotations
import hashlib, json, math, statistics as st, sys, time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
LABS = REPO / "deliverables" / "QIR-BF16-1.2" / "research"
sys.path.insert(0, str(LABS / "attention_lab"))
sys.path.insert(0, str(LABS / "final_campaign"))
sys.path.insert(0, str(LABS / "workload_replay"))

from attn_reference import attn_chunked_ref            # noqa: E402
from public_attn_port import attention_sub_quad_public  # noqa: E402
from triton_fa_factorial import fa_factorial, CELLS     # noqa: E402

SEED = 20261212
WORKPOINTS = ["BDU1024", "UPL1920", "BDAportrait", "RLG2752"]
RES_MAP = {"BDU1024": "1024x1024 (R1)", "UPL1920": "1920x1088 (R2)",
           "BDAportrait": "2048x1536=1536x2048 tokens (R3)", "RLG2752": "2752x1536 (R4)"}

def wp_shape(name: str):
    reg = json.load(open(LABS / "workload_replay" / "REAL_SHAPE_REGISTRY_V2.json"))
    for wp in reg["attention_workpoints"]:
        if wp["name"] == name:
            return wp["B"], wp["H"], wp["D"], wp["Q_len"], wp["KV_len"]
    raise KeyError(name)

def materialize(wp: str, seed: int = SEED):
    """D2 tensors in PRODUCT layout (B,N,H*D) bf16 — the qwen_image21 call convention."""
    B, H, D, Q, KV = wp_shape(wp)
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(1, Q, H * D, generator=g).to(torch.bfloat16)
    k = torch.randn(1, KV, H * D, generator=g).to(torch.bfloat16)
    v = torch.randn(1, KV, H * D, generator=g).to(torch.bfloat16)
    return q, k, v, (B, H, D, Q, KV)

def sha256_t(t) -> str:
    return hashlib.sha256(t.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()

# ---------------- backends ----------------

def run_r0(q, k, v, H):
    out, meta = attention_sub_quad_public(q, k, v, heads=H)
    return out, meta

def run_a7(q, k, v, H, cell: str):
    """operator path from product layout: permuted views (zero copy) -> kernel -> product-layout copy."""
    B, Nq, HD = q.shape
    D = HD // H
    qh = q.view(B, Nq, H, D).permute(0, 2, 1, 3)
    kh = k.view(1, -1, H, D).permute(0, 2, 1, 3)
    vh = v.view(1, -1, H, D).permute(0, 2, 1, 3)
    e, m, s = CELLS[cell]
    o = fa_factorial(qh, kh, vh, use_exp2=e, mask_elim=m, num_stages=s)
    return o.permute(0, 2, 1, 3).reshape(B, Nq, HD)

def run_a7_kernel_only(qh, kh, vh, cell: str):
    """pure kernel latency on contiguous (1,H,L,D) tensors."""
    e, m, s = CELLS[cell]
    return fa_factorial(qh, kh, vh, use_exp2=e, mask_elim=m, num_stages=s)

# ---------------- timing ----------------

def bench(fn, warmup=10, iters=30):
    import torch
    for _ in range(warmup):
        fn()
        # E0037 isolation fix: chained unsynced launches reproducibly fault on this
        # host (3x aperture violation with warmup=10 unsynced; warmup=2 and
        # per-call-synced variants pass 10/10). Sync per warmup call does not
        # alter the timed protocol (event pair + sync per iteration below).
        torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        samples.append(round(s.elapsed_time(e), 6))
    return samples

def stats(xs):
    xs2 = sorted(xs)
    n = len(xs)
    return {"n": n, "p50": round(xs2[n // 2], 4), "mean": round(st.fmean(xs), 4),
            "std": round(st.pstdev(xs), 4), "cv": round(st.pstdev(xs) / st.fmean(xs), 5),
            "min": round(xs2[0], 4), "p90": round(xs2[min(n - 1, math.ceil(0.90 * n) - 1)], 4),
            "p95": round(xs2[min(n - 1, math.ceil(0.95 * n) - 1)], 4), "max": xs2[-1],
            "samples": [round(x, 4) for x in xs]}

def append(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

# ---------------- numerics ----------------

def fp32_ref_chunked(qh, kh, vh, q_chunk=2048, kv_chunk=512):
    import torch
    """memory-bounded exact fp32 reference, chunked over BOTH query and kv axes."""
    B, H, Q, D = qh.shape
    _, _, KV, _ = kh.shape
    out = torch.empty(B, H, Q, D, dtype=torch.float32, device=qh.device)
    for q0 in range(0, Q, q_chunk):
        out[:, :, q0:q0 + q_chunk] = attn_chunked_ref(
            qh[:, :, q0:q0 + q_chunk], kh, vh, kv_chunk=kv_chunk)
    return out

def to_head_layout(out_prod, H):
    """(B,N,H*D) -> (B,H,N,D) fp32"""
    import torch
    B, N, HD = out_prod.shape
    return out_prod.view(B, N, H, HD // H).permute(0, 2, 1, 3).float()

def numeric_report(out_h32, ref32):
    import torch
    d = out_h32 - ref32
    ref_n = ref32.norm()
    cos = torch.nn.functional.cosine_similarity(
        out_h32.flatten().unsqueeze(0), ref32.flatten().unsqueeze(0)).item()
    ref_bf16 = ref32.to(torch.bfloat16)
    out_bf16 = out_h32.to(torch.bfloat16)
    mism = (out_bf16 != ref_bf16)
    # 1-ULP-bounded mismatch (gate v2): |diff| beyond one bf16 step at element scale,
    # floored at tensor RMS scale (near-zero refs would otherwise give degenerate 0-width ULPs)
    rms = float(ref32.pow(2).mean().sqrt())
    step = torch.maximum(ref_bf16.float().abs(), torch.full_like(ref_bf16, rms)) * 2 ** -7
    beyond1 = ((out_h32 - ref32).abs() > step)
    mism_gt1ulp = int(beyond1.sum())
    # signed-zero difference: both zero but different sign bit
    a = out_h32 == 0
    b = ref32 == 0
    both = a & b
    sz = int(((torch.signbit(out_h32) != torch.signbit(ref32)) & both).sum())
    return {"rel_l2": float(d.norm() / ref_n), "max_abs": float(d.abs().max()),
            "mean_abs": float(d.abs().mean()), "rmse": float(d.pow(2).mean().sqrt()),
            "cosine": float(cos), "nan_inf": int((~torch.isfinite(out_h32)).sum()),
            "mismatch_count": int(mism.sum()), "mismatch_ratio": float(mism.float().mean()),
            "mismatch_gt1ulp_count": mism_gt1ulp, "mismatch_gt1ulp_ratio": float(mism_gt1ulp / mism.numel()),
            "signed_zero_diff": sz}

def bitwise_ratio(a, b):
    import torch
    return float((a.view(torch.int16) == b.view(torch.int16)).float().mean().item())

def free_mib():
    import torch
    return round(torch.cuda.mem_get_info()[0] / 2**20, 1)

def ts():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
