#!/usr/bin/env python3
"""QIR-A7-FA2 block-level competition runner (FAC21-FAC23).

Real Qwen-Image-2.1 bf16 DiT block-0 weights (safe-sliced safetensors read),
single-block forward replay. ONLY variable = attention backend
{A7 STRICT T4, A7 PERF T7, FA05 rocwmma, FA02 triton-amd}.
Replay semantics identical to QIR-A7-F0 qaf_block.py (cached-prefix per-step
cost model, shared disclosed omissions; see that file's docstring).
"""
from __future__ import annotations
import argparse, json, struct, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "QIR-A7-F0" / "benchmarks"))
from qaf_common import (WORKPOINTS, RES_MAP, run_a7, bench, stats,  # noqa: E402
                        append, free_mib, ts, wp_shape)
import fac_backends  # noqa: E402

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

def rms_qk(x, weight, eps: float = 1e-6):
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

def modnorm(x, scale, Q_start, eps: float = 1e-6):
    ln = F.layer_norm(x.float(), (x.shape[-1],), eps=eps)
    m = torch.zeros(1, x.shape[1], 1, device=x.device, dtype=torch.float32)
    m[:, Q_start:] = 1.0
    return (ln * (1 + scale.float() * m)).to(torch.bfloat16)

def get_fa02():
    sys.path.insert(0, str(Path.home() / "qir/a7_fa2/fa2_site"))
    from flash_attn.flash_attn_interface import flash_attn_gpu
    def run(qf, kf, vf, H):
        B, Nq, HD = qf.shape
        D = HD // H
        out, *_ = flash_attn_gpu.fwd(qf.view(B, Nq, H, D).contiguous(),
                                     kf.view(B, -1, H, D).contiguous(),
                                     vf.view(B, -1, H, D).contiguous(),
                                     None, None, 0.0, D ** -0.5, False, -1, -1, 0.0, False)
        return out.reshape(B, Nq, HD)
    return run

BACKEND_RUNNERS = {
    "strict": lambda qf, kf, vf, H: run_a7(qf, kf, vf, H, "T4"),
    "perf": lambda qf, kf, vf, H: run_a7(qf, kf, vf, H, "T7"),
    "fa05": lambda qf, kf, vf, H: fac_backends.run_fa05(qf, kf, vf, H),
}

def attn_subgraph(h1, Q_start, w, backend, fa02=None):
    q = h1[:, Q_start:] @ w["attn.to_q.weight"].T
    k = h1 @ w["attn.to_k.weight"].T
    v = h1 @ w["attn.to_v.weight"].T
    B, Nq, HD = q.shape
    H, D = 32, HD // 32
    qn = rms_qk(q.view(B, Nq, H, D), w["attn.norm_q.weight"])
    kn = rms_qk(k.view(B, -1, H, D), w["attn.norm_k.weight"])
    qf = qn.reshape(B, Nq, HD)
    kf = kn.reshape(B, -1, HD)
    if backend == "fa02":
        core = fa02(qf, kf, v, H)
    else:
        core = BACKEND_RUNNERS[backend](qf, kf, v, H)
    return core @ w["attn.to_out.0.weight"].T

def block_forward(x0, mod, Q_start, w, backend, fa02=None):
    s1, g1, s2, g2 = mod
    h1 = modnorm(x0, s1, Q_start)
    a_out = attn_subgraph(h1, Q_start, w, backend, fa02)
    x = x0.clone()
    x[:, Q_start:] = x[:, Q_start:] + g1 * a_out
    h2 = modnorm(x[:, Q_start:], s2, 0)
    gu = h2 @ w["img_mlp.gate_up.weight"].T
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

    fa02 = None
    try:
        fa02 = get_fa02()
        HAS_FA02 = True
    except Exception as e:  # noqa: BLE001
        append(a.out, {"rec": "fa02_import_fail", "err": str(e)[:300], "ts": ts()})
        HAS_FA02 = False

    w, wbytes = block0_weights()
    append(a.out, {"rec": "weights", "bytes": wbytes, "tensors": len(w), "ts": ts()})
    mod = make_mod(20261212)

    for wp in WORKPOINTS:
        _, H, D, Q, KV = wp_shape(wp)
        prefix = KV - Q
        g = torch.Generator(device="cpu").manual_seed(20261212 + Q)
        x0 = (torch.randn(1, KV, 4096, generator=g) * 1.0).to(torch.bfloat16).cuda()

        be = ["strict", "perf", "fa05"] + (["fa02"] if HAS_FA02 else [])
        outs = {}
        for backend in be:
            outs[backend] = block_forward(x0, mod, prefix, w, backend, fa02)
            torch.cuda.synchronize()  # E0037 discipline
        for b in be[1:]:
            d = outs[b].float() - outs["strict"].float()
            append(a.out, {"rec": "block_numeric", "wp": wp, "variant": b,
                           "block_rel_l2_vs_strict": float(d.norm() / outs["strict"].float().norm()),
                           "block_max_abs_vs_strict": float(d.abs().max()),
                           "nan_inf": int((~torch.isfinite(outs[b].float())).sum()), "ts": ts()})
        del outs
        torch.cuda.empty_cache()

        order = be if a.proc_id % 2 == 1 else be[::-1]
        for pos, backend in enumerate(order):
            samples = bench(lambda: block_forward(x0, mod, prefix, w, backend, fa02),
                            warmup=a.warmup, iters=a.iters)
            append(a.out, {"rec": "block_perf", "proc": a.proc_id, "wp": wp, "res": RES_MAP[wp],
                           "variant": backend, "order_pos": pos, **stats(samples),
                           "free_end": free_mib(), "ts": ts()})
        h1 = modnorm(x0, mod[0], prefix)
        for backend in be:
            samples = bench(lambda: attn_subgraph(h1, prefix, w, backend, fa02),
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
