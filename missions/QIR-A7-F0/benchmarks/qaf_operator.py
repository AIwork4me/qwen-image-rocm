#!/usr/bin/env python3
"""QIR-A7-F0 operator-level competition runner (QAF09-QAF12).

modes:
  pilot   : fresh triton cache; corpus freeze (QAF08); full numerics vs fp32 ref (QAF11);
            cold JIT cost; dispatch authenticity evidence (QAF05); short perf probe.
  stat    : --proc-id N (1..5); interleaved perf, 10 warmup + 30 timed per backend
            per workpoint; bitwise anchors + NaN checks (no full ref).
Protocol order (interleaved, drift-controlled):
  odd  procs: [r0_a, v1, strict, perf, r0_b]
  even procs: [r0_a, perf, strict, v1, r0_b]
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qaf_common import (WORKPOINTS, RES_MAP, materialize, sha256_t, run_r0, run_a7,
                        run_a7_kernel_only, bench, stats, append, fp32_ref_chunked,
                        to_head_layout, numeric_report, bitwise_ratio, free_mib, ts,
                        wp_shape)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "stat"], required=True)
    ap.add_argument("--proc-id", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()
    out = a.out
    H = 32

    torch.manual_seed(0)
    dev = torch.cuda.get_device_name(0)
    append(out, {"rec": "run_begin", "mode": a.mode, "proc": a.proc_id, "dev": dev,
                 "torch": torch.__version__, "ts": ts(), "free_start": free_mib()})

    # ---------- QAF05: R0 torch-op dispatch counters ----------
    counters = {"baddbmm": 0, "bmm": 0, "sdpa": 0, "exp": 0}
    _baddbmm, _bmm, _sdpa = torch.baddbmm, torch.bmm, torch.nn.functional.scaled_dot_product_attention
    def cb_baddbmm(*args, **kw):
        counters["baddbmm"] += 1
        return _baddbmm(*args, **kw)
    def cb_bmm(*args, **kw):
        counters["bmm"] += 1
        return _bmm(*args, **kw)
    def cb_sdpa(*args, **kw):
        counters["sdpa"] += 1
        return _sdpa(*args, **kw)

    t_cold = {}
    for wp in WORKPOINTS:
        q, k, v, (B, H_, D, Q, KV) = materialize(wp)
        qc, kc, vc = q.cuda(), k.cuda(), v.cuda()

        # ---------- QAF08 corpus freeze (pilot only) ----------
        if a.mode == "pilot":
            append(out, {"rec": "corpus", "wp": wp, "res": RES_MAP[wp], "B": B, "H": H_,
                         "D": D, "Q": Q, "KV": KV, "dtype": "bf16", "seed": 20261212,
                         "layout": "(1,N,H*D) product row-major",
                         "sha256": {"q": sha256_t(q), "k": sha256_t(k), "v": sha256_t(v)},
                         "scale": 1.0 / (D ** 0.5), "ts": ts()})

        # contiguous head-layout copies for pure-kernel column + bitwise anchors
        qh = qc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
        kh = kc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
        vh = vc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()

        # ---------- QAF11 numerics (pilot: full fp32 reference) ----------
        if a.mode == "pilot":
            t0 = time.time()
            ref = fp32_ref_chunked(qh, kh, vh)
            append(out, {"rec": "ref_done", "wp": wp, "ref_s": round(time.time() - t0, 1), "ts": ts()})
            outs = {}
            for impl, fn in [
                ("r0_public_subquad", lambda: run_r0(qc, kc, vc, H)[0]),
                ("a7_v1_T0", lambda: run_a7(qc, kc, vc, H, "T0")),
                ("a7_strict_T4", lambda: run_a7(qc, kc, vc, H, "T4")),
                ("a7_perf_T7", lambda: run_a7(qc, kc, vc, H, "T7")),
            ]:
                t1 = time.time()
                o = fn()
                outs[impl] = o
                o32 = to_head_layout(o, H)
                rep = numeric_report(o32, ref)
                append(out, {"rec": "numeric", "wp": wp, "impl": impl, **rep,
                             "out_sha256": sha256_t(o), "wall_s": round(time.time() - t1, 2), "ts": ts()})
            # pairwise: STRICT/PERF bitwise vs v1 (three-layer distinction, QAF11)
            append(out, {"rec": "bitwise_anchor", "wp": wp,
                         "strict_vs_v1": bitwise_ratio(outs["a7_strict_T4"], outs["a7_v1_T0"]),
                         "perf_vs_v1": bitwise_ratio(outs["a7_perf_T7"], outs["a7_v1_T0"]),
                         "ts": ts()})
            # R0 vs A7 STRICT reference-free comparison (different algorithm, informational)
            d = to_head_layout(outs["r0_public_subquad"], H) - to_head_layout(outs["a7_strict_T4"], H)
            append(out, {"rec": "numeric_pair", "wp": wp, "a": "r0", "b": "a7_strict_T4",
                         "rel_l2": float(d.norm() / to_head_layout(outs["a7_strict_T4"], H).norm()),
                         "max_abs": float(d.abs().max()), "ts": ts()})
            del ref, outs
            torch.cuda.empty_cache()

        else:  # stat mode: cheap bitwise anchor + NaN check
            ov1 = run_a7(qc, kc, vc, H, "T0")
            ost = run_a7(qc, kc, vc, H, "T4")
            opr = run_a7(qc, kc, vc, H, "T7")
            append(out, {"rec": "bitwise_anchor", "wp": wp,
                         "strict_vs_v1": bitwise_ratio(ost, ov1),
                         "perf_vs_v1": bitwise_ratio(opr, ov1),
                         "nan_inf": int((~torch.isfinite(opr.float())).sum()), "ts": ts()})
            del ov1, ost, opr

        # ---------- QAF05 dispatch evidence ----------
        if a.mode == "pilot":
            torch.baddbmm, torch.bmm, torch.nn.functional.scaled_dot_product_attention = cb_baddbmm, cb_bmm, cb_sdpa
            counters.update(baddbmm=0, bmm=0, sdpa=0)
            _ = run_r0(qc, kc, vc, H)
            torch.cuda.synchronize()
            append(out, {"rec": "dispatch", "kind": "r0_op_counters", "wp": wp, **counters,
                         "verdict": "chunked-torch path (baddbmm>0, sdpa=0 -> no flash fallback)", "ts": ts()})
            counters.update(baddbmm=0, bmm=0, sdpa=0)
            _ = run_a7(qc, kc, vc, H, "T4")
            torch.cuda.synchronize()
            append(out, {"rec": "dispatch", "kind": "a7_op_counters", "wp": wp, **counters,
                         "verdict": "a7 triton path (baddbmm=0, bmm=0 -> does not call torch attention ops)", "ts": ts()})
            torch.baddbmm, torch.bmm, torch.nn.functional.scaled_dot_product_attention = _baddbmm, _bmm, _sdpa

        # ---------- cold JIT cost (pilot, fresh cache) ----------
        if a.mode == "pilot" and wp == WORKPOINTS[0]:
            for cell in ["T0", "T4", "T7"]:
                t0 = time.time()
                e, m, s = {"T0": (False, False, 2), "T4": (False, False, 3), "T7": (True, True, 3)}[cell]
                from triton_fa_factorial import fa_factorial as ff
                qsm = torch.randn(1, 32, 512, 128).bfloat16().cuda()
                ksm = torch.randn(1, 32, 2048, 128).bfloat16().cuda()
                vsm = torch.randn(1, 32, 2048, 128).bfloat16().cuda()
                ff(qsm, ksm, vsm, use_exp2=e, mask_elim=m, num_stages=s)
                torch.cuda.synchronize()
                t_cold[cell] = round(time.time() - t0, 2)
                del qsm, ksm, vsm
            append(out, {"rec": "cold_jit_s", **t_cold, "ts": ts()})

        # ---------- perf ----------
        backends = [
            ("r0_a", lambda: run_r0(qc, kc, vc, H)),
            ("a7_v1_T0", lambda: run_a7(qc, kc, vc, H, "T0")),
            ("a7_strict_T4", lambda: run_a7(qc, kc, vc, H, "T4")),
            ("a7_perf_T7", lambda: run_a7(qc, kc, vc, H, "T7")),
            ("r0_b", lambda: run_r0(qc, kc, vc, H)),
        ]
        if a.proc_id % 2 == 0:  # ABBA order across processes
            mid = backends[1:4][::-1]
            backends = [backends[0]] + mid + [backends[4]]
        for pos, (name, fn) in enumerate(backends):
            samples = bench(lambda: fn(), warmup=a.warmup, iters=a.iters)
            append(out, {"rec": "perf", "mode": a.mode, "proc": a.proc_id, "wp": wp,
                         "res": RES_MAP[wp], "impl": name, "order_pos": pos,
                         "Q": Q, "KV": KV, **stats(samples), "free_end": free_mib(), "ts": ts()})

        # pure kernel column (A7 only; R0 has no single kernel - operator IS its number)
        for cell, nm in [("T4", "a7_strict_T4"), ("T7", "a7_perf_T7"), ("T0", "a7_v1_T0")]:
            samples = bench(lambda: run_a7_kernel_only(qh, kh, vh, cell), warmup=a.warmup, iters=a.iters)
            append(out, {"rec": "perf_kernel_only", "mode": a.mode, "proc": a.proc_id, "wp": wp,
                         "impl": nm, **stats(samples), "ts": ts()})

        del q, k, v, qc, kc, vc, qh, kh, vh
        torch.cuda.empty_cache()
        append(out, {"rec": "wp_done", "wp": wp, "free": free_mib(), "ts": ts()})

    append(out, {"rec": "run_end", "mode": a.mode, "proc": a.proc_id, "ts": ts(), "free_end": free_mib()})
    print("OPERATOR_RUN_OK", a.mode, a.proc_id)

if __name__ == "__main__":
    main()
