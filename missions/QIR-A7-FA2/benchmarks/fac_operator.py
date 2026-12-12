#!/usr/bin/env python3
"""QIR-A7-FA2 operator-level competition runner (FAC09-FAC16).

modes:
  pilot  : corpus freeze re-verify (SHA-256 vs QIR-A7-F0 E0022), full numerics
           vs fp32 chunked reference for every qualified backend (FAC17-19),
           determinism, cold-JIT cost, short perf probe, dispatch counters.
  stat   : --proc-id N (1..5+); interleaved perf, 10 warmup + 30 timed per
           backend per workpoint (FAC12/15). Order (drift-controlled):
             odd  procs: [strict, perf, fa05, fa02]
             even procs: [fa02, fa05, perf, strict]
Backends (all complete-operator, product layout (1,N,H*D) bf16 in/out):
  a7_strict_T4 / a7_perf_T7 (frozen), fa05_rocwmma, fa02_triton_amd (optional
  via FA2_ENABLE env, requires PYTHONPATH=~/qir/a7_fa2/fa2_site).
R0 excluded from championship (historical anchor only, prior mission).
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "QIR-A7-F0" / "benchmarks"))
from qaf_common import (WORKPOINTS, RES_MAP, materialize, sha256_t, run_a7,  # noqa: E402
                        run_a7_kernel_only, bench, stats, append, fp32_ref_chunked,
                        to_head_layout, numeric_report, bitwise_ratio, free_mib, ts)
import fac_backends  # noqa: E402

def fp32_ref_synced(qh, kh, vh):
    """INCIDENT-001 mitigation: per-chunk sync wrapper around the frozen
    chunked reference (untimed path; qaf_common.py itself untouched)."""
    from attn_reference import attn_chunked_ref
    B, H_, Q, D = qh.shape
    _, _, KV, _ = kh.shape
    out = torch.empty(B, H_, Q, D, dtype=torch.float32, device=qh.device)
    for q0 in range(0, Q, 2048):
        out[:, :, q0:q0 + 2048] = attn_chunked_ref(
            qh[:, :, q0:q0 + 2048], kh, vh, kv_chunk=512)
        torch.cuda.synchronize()  # E0036/E0037/INCIDENT-001 discipline
    return out

H = 32

_fa02_gpu = None

def get_fa02():
    global _fa02_gpu
    sys.path.insert(0, str(Path.home() / "qir/a7_fa2/fa2_site"))
    from flash_attn.flash_attn_interface import flash_attn_gpu  # noqa
    _fa02_gpu = flash_attn_gpu
    def run_fa02(q, k, v, Hh):
        # dao_ai fwd expects BSHD (B, seq, heads, dim) — the product layout
        # (1,N,H*D) viewed 4-D is exactly that, zero-copy.
        B, Nq, HD = q.shape
        D = HD // Hh
        out, _lse, _S, _rng = flash_attn_gpu.fwd(
            q.view(B, Nq, Hh, D).contiguous(), k.view(B, -1, Hh, D).contiguous(),
            v.view(B, -1, Hh, D).contiguous(),
            None, None, 0.0, D ** -0.5, False, -1, -1, 0.0, False)
        return out.reshape(B, Nq, HD)
    return run_fa02

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "stat"], required=True)
    ap.add_argument("--proc-id", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()

    fa02 = None
    if os.environ.get("FA2_ENABLE", "1") == "1":
        try:
            fa02 = get_fa02()
            FA02_OK = True
        except Exception as e:  # noqa: BLE001
            append(a.out, {"rec": "fa02_import_fail", "err": str(e)[:300], "ts": ts()})
            FA02_OK = False
    else:
        FA02_OK = False

    dev = torch.cuda.get_device_name(0)
    append(a.out, {"rec": "run_begin", "mode": a.mode, "proc": a.proc_id, "dev": dev,
                   "torch": torch.__version__, "fa02": FA02_OK, "ts": ts(), "free_start": free_mib()})

    for wp in WORKPOINTS:
        q, k, v, (B, H_, D, Q, KV) = materialize(wp)
        qc, kc, vc = q.cuda(), k.cuda(), v.cuda()
        qh = qc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
        kh = kc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
        vh = vc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()

        if a.mode == "pilot":
            append(a.out, {"rec": "corpus", "wp": wp, "res": RES_MAP[wp], "B": B, "H": H_,
                           "D": D, "Q": Q, "KV": KV, "dtype": "bf16", "seed": 20261212,
                           "sha256": {"q": sha256_t(q), "k": sha256_t(k), "v": sha256_t(v)},
                           "scale": 1.0 / (D ** 0.5), "ts": ts()})
            # FA05/FA02 numerics vs independent fp32 reference (FAC17/19)
            ref = fp32_ref_synced(qh, kh, vh)
            outs = {"a7_strict_T4": run_a7(qc, kc, vc, H, "T4"),
                    "a7_perf_T7": run_a7(qc, kc, vc, H, "T7"),
                    "fa05_rocwmma": fac_backends.run_fa05(qc, kc, vc, H)}
            if FA02_OK:
                outs["fa02_triton_amd"] = fa02(qc, kc, vc, H)
            for impl, o in outs.items():
                rep = numeric_report(to_head_layout(o, H), ref)
                o2 = None
                if impl == "fa05_rocwmma":
                    o2 = fac_backends.run_fa05(qc, kc, vc, H)
                elif FA02_OK and impl == "fa02_triton_amd":
                    o2 = fa02(qc, kc, vc, H)
                elif impl == "a7_strict_T4":
                    o2 = run_a7(qc, kc, vc, H, "T4")
                elif impl == "a7_perf_T7":
                    o2 = run_a7(qc, kc, vc, H, "T7")
                torch.cuda.synchronize()
                rep["deterministic_bitwise"] = (bitwise_ratio(o, o2) == 1.0) if o2 is not None else None
                append(a.out, {"rec": "numeric", "wp": wp, "impl": impl, **rep,
                               "out_sha256": sha256_t(o), "ts": ts()})
            append(a.out, {"rec": "bitwise_anchor", "wp": wp,
                           "strict_vs_v1": bitwise_ratio(outs["a7_strict_T4"], run_a7(qc, kc, vc, H, "T0")),
                           "ts": ts()})
            del ref, outs
            torch.cuda.empty_cache()

        # ---------- perf (complete operator latency, FAC12) ----------
        backends = [
            ("a7_strict_T4", lambda: run_a7(qc, kc, vc, H, "T4")),
            ("a7_perf_T7", lambda: run_a7(qc, kc, vc, H, "T7")),
            ("fa05_rocwmma", lambda: fac_backends.run_fa05(qc, kc, vc, H)),
        ]
        if FA02_OK:
            backends.append(("fa02_triton_amd", lambda: fa02(qc, kc, vc, H)))
        if a.proc_id % 2 == 0:
            backends = backends[::-1]
        for pos, (name, fn) in enumerate(backends):
            samples = bench(fn, warmup=a.warmup, iters=a.iters)
            append(a.out, {"rec": "perf", "mode": a.mode, "proc": a.proc_id, "wp": wp,
                           "res": RES_MAP[wp], "impl": name, "order_pos": pos,
                           "Q": Q, "KV": KV, **stats(samples), "free_end": free_mib(), "ts": ts()})

        # pure kernel column (Ranking 3): A7 on head layout; FA05 direct head layout
        for cell, nm in [("T4", "a7_strict_T4"), ("T7", "a7_perf_T7")]:
            samples = bench(lambda: run_a7_kernel_only(qh, kh, vh, cell), warmup=a.warmup, iters=a.iters)
            append(a.out, {"rec": "perf_kernel_only", "mode": a.mode, "proc": a.proc_id, "wp": wp,
                           "impl": nm, **stats(samples), "ts": ts()})
        samples = bench(lambda: fac_backends.run_fa05_kernel_only(qh, kh, vh), warmup=a.warmup, iters=a.iters)
        append(a.out, {"rec": "perf_kernel_only", "mode": a.mode, "proc": a.proc_id, "wp": wp,
                       "impl": "fa05_rocwmma", **stats(samples), "ts": ts()})
        if FA02_OK:
            def fa02_kernel_only():
                out, _lse, _S, _rng = _fa02_gpu.fwd(
                    qc.view(1, Q, H, D).contiguous(), kc.view(1, -1, H, D).contiguous(),
                    vh_bshd := vc.view(1, -1, H, D).contiguous(),
                    None, None, 0.0, D ** -0.5, False, -1, -1, 0.0, False)
                return out
            samples = bench(fa02_kernel_only, warmup=a.warmup, iters=a.iters)
            append(a.out, {"rec": "perf_kernel_only", "mode": a.mode, "proc": a.proc_id, "wp": wp,
                           "impl": "fa02_triton_amd", **stats(samples), "ts": ts()})

        del q, k, v, qc, kc, vc, qh, kh, vh
        torch.cuda.empty_cache()
        append(a.out, {"rec": "wp_done", "wp": wp, "free": free_mib(), "ts": ts()})

    append(a.out, {"rec": "run_end", "mode": a.mode, "proc": a.proc_id, "ts": ts(), "free_end": free_mib()})
    print("OPERATOR_RUN_OK", a.mode, a.proc_id)

if __name__ == "__main__":
    main()
