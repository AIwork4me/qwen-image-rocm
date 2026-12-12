#!/usr/bin/env python3
"""QIR-A7-F0 block-level competition runner (QAF13-QAF15).

Real Qwen-Image-2.1 bf16 DiT block-0 weights (safe-sliced safetensors read),
single-block forward replay, ONLY variable = attention backend {R0, A7 STRICT, A7 PERF}.

Replay semantics (D2-disclosed, cached-prefix per-step cost model):
- joint sequence N = KV_len; target rows = last Q_len rows (prefix frozen by cache)
- LN1(mod scale: prefix rows 1+0, target rows 1+s1) -> to_q(target)/to_k/to_v(joint)
- shared RMS QK-norm (norm_q/norm_k weights; RoPE omitted - pe_embedder is outside
  block-0 scope; shared omission, identical for all backends, disclosed)
- core attention = BACKEND UNDER TEST (product layout in/out, layout overheads included)
- to_out -> gated residual (target rows); LN2(mod s2) -> SwiGLU MLP (target rows) -> gated residual
"""
from __future__ import annotations
import argparse, json, struct, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qaf_common import (WORKPOINTS, RES_MAP, materialize, run_r0, run_a7, bench, stats,
                        append, free_mib, ts, wp_shape)

WEIGHTS = Path("/mnt/c/Users/Rocm/Desktop/image/weights/comfyui-split/diffusion_models/qwen_image_2.1_bf16.safetensors")
BLK = "transformer_blocks.0."
KEYS = ["attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.to_out.0.weight",
        "attn.norm_q.weight", "attn.norm_k.weight", "img_mlp.gate_up.weight", "img_mlp.out.weight"]

def block0_weights():
    import numpy as np
    with open(WEIGHTS, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
    w = {}
    tot = 0
    for kk in KEYS:
        meta = hdr[BLK + kk]
        s, e = meta["data_offsets"]
        with open(WEIGHTS, "rb") as f:
            f.seek(base + s)
            raw = f.read(e - s)
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(meta["shape"])
        w[kk] = torch.from_numpy(arr.copy().view(np.int16)).view(torch.bfloat16).cuda()
        tot += e - s
    return w, tot

def rms_qk(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """x [1,N,H,D] bf16 -> rms-normed bf16 (per head over D)."""
    xf = x.float()
    n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (n * weight.float()).to(torch.bfloat16)

def make_mod(seed: int, hidden: int = 4096):
    g = torch.Generator(device="cpu").manual_seed(seed)
    def rk():
        return torch.randn(1, 1, hidden, generator=g).cuda()
    s1, s2 = rk() * 0.5, rk() * 0.5
    g1, g2 = torch.tanh(rk() * 0.5), torch.tanh(rk() * 0.5)
    return s1, g1, s2, g2

def modnorm(x: torch.Tensor, scale: torch.Tensor, Q_start: int, eps: float = 1e-6) -> torch.Tensor:
    """LayerNorm(no affine) * (1+scale); prefix rows use scale=0 (t=0 modulation row)."""
    ln = F.layer_norm(x.float(), (x.shape[-1],), eps=eps)
    m = torch.zeros(1, x.shape[1], 1, device=x.device, dtype=torch.float32)
    m[:, Q_start:] = 1.0
    return (ln * (1 + scale.float() * m)).to(torch.bfloat16)

def attn_subgraph(h1: torch.Tensor, Q_start: int, w, backend: str):
    q = h1[:, Q_start:] @ w["attn.to_q.weight"].T                       # [1,Q,4096]
    k = h1 @ w["attn.to_k.weight"].T
    v = h1 @ w["attn.to_v.weight"].T
    B, Nq, HD = q.shape
    H, D = 32, HD // 32
    qn = rms_qk(q.view(B, Nq, H, D), w["attn.norm_q.weight"])
    kn = rms_qk(k.view(B, -1, H, D), w["attn.norm_k.weight"])
    qf = qn.reshape(B, Nq, HD)
    if backend == "r0":
        core, _ = run_r0(qf, kn.reshape(B, -1, HD), v, H)
    else:
        core = run_a7(qf, kn.reshape(B, -1, HD), v, H, "T4" if backend == "strict" else "T7")
    return core @ w["attn.to_out.0.weight"].T

def block_forward(x: torch.Tensor, mod, Q_start: int, w, backend: str):
    s1, g1, s2, g2 = mod
    h1 = modnorm(x, s1, Q_start)
    a_out = attn_subgraph(h1, Q_start, w, backend)                      # [1,Q,4096]
    x = x.clone()
    x[:, Q_start:] = x[:, Q_start:] + g1 * a_out
    h2 = modnorm(x[:, Q_start:], s2, 0)                                 # target rows only (cache semantics)
    gu = h2 @ w["img_mlp.gate_up.weight"].T                             # [1,Q,24576]
    gate, up = gu.chunk(2, dim=-1)
    mlp = (F.silu(gate.float()).to(torch.bfloat16) * up) @ w["img_mlp.out.weight"].T
    x[:, Q_start:] = x[:, Q_start:] + g2 * mlp
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc-id", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()

    w, wbytes = block0_weights()
    append(a.out, {"rec": "weights", "bytes": wbytes, "tensors": len(w), "ts": ts()})
    mod = make_mod(20261212)

    for wp in WORKPOINTS:
        _, H, D, Q, KV = wp_shape(wp)
        prefix = KV - Q
        g = torch.Generator(device="cpu").manual_seed(20261212 + Q)
        x0 = (torch.randn(1, KV, 4096, generator=g) * 1.0).to(torch.bfloat16).cuda()

        outs = {}
        for backend in ["r0", "strict", "perf"]:
            outs[backend] = block_forward(x0, mod, prefix, w, backend)
            # E0037 isolation fix: unsynced chained block_forwards reproducibly fault
            # (3x aperture violation); synced calls pass 10/10. Timing protocol unaffected
            # (bench() below syncs per iteration regardless).
            torch.cuda.synchronize()
        for b in ["strict", "perf"]:
            d = outs[b].float() - outs["r0"].float()
            append(a.out, {"rec": "block_numeric", "wp": wp, "variant": b,
                           "block_rel_l2_vs_r0": float(d.norm() / outs["r0"].float().norm()),
                           "block_max_abs_vs_r0": float(d.abs().max()),
                           "nan_inf": int((~torch.isfinite(outs[b].float())).sum()), "ts": ts()})
        del outs
        torch.cuda.empty_cache()

        # perf: full block, interleaved r0->strict->perf (even procs reversed)
        order = ["r0", "strict", "perf"] if a.proc_id % 2 == 1 else ["r0", "perf", "strict"]
        for pos, backend in enumerate(order):
            samples = bench(lambda: block_forward(x0, mod, prefix, w, backend),
                            warmup=a.warmup, iters=a.iters)
            append(a.out, {"rec": "block_perf", "proc": a.proc_id, "wp": wp, "res": RES_MAP[wp],
                           "variant": backend, "order_pos": pos, **stats(samples),
                           "free_end": free_mib(), "ts": ts()})
        # attention subgraph timing (Amdahl share, per backend)
        h1 = modnorm(x0, mod[0], prefix)
        for backend in ["r0", "strict", "perf"]:
            samples = bench(lambda: attn_subgraph(h1, prefix, w, backend),
                            warmup=a.warmup, iters=a.iters)
            append(a.out, {"rec": "attn_subgraph_perf", "proc": a.proc_id, "wp": wp,
                           "variant": backend, **stats(samples), "ts": ts()})
        del x0, h1
        torch.cuda.empty_cache()
        append(a.out, {"rec": "wp_done", "wp": wp, "free": free_mib(), "ts": ts()})

    append(a.out, {"rec": "run_end", "proc": a.proc_id, "ts": ts(), "free_end": free_mib()})
    print("BLOCK_RUN_OK", a.proc_id)

if __name__ == "__main__":
    main()
