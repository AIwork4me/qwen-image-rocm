#!/usr/bin/env python3
"""QIR-A7-F0 independent reproduction (QAF31).

Fresh process: reload frozen corpus (verify SHA-256 against E0022 freeze),
full fp32-reference numerics incl. 1-ULP-bounded gate (v2) on UPL1920 + RLG2752,
interleaved perf 30 iters. Compared offline against E0023-E0027 CI95.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qaf_common import (materialize, sha256_t, run_r0, run_a7, bench, stats, append,
                        fp32_ref_chunked, to_head_layout, numeric_report, bitwise_ratio,
                        free_mib, ts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    for wp in ["UPL1920", "RLG2752"]:
        q, k, v, (B, H, D, Q, KV) = materialize(wp)
        h = {"q": sha256_t(q), "k": sha256_t(k), "v": sha256_t(v)}
        append(a.out, {"rec": "corpus_check", "wp": wp, "sha256": h, "ts": ts()})
        qc, kc, vc = q.cuda(), k.cuda(), v.cuda()
        qh = qc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
        kh = kc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
        vh = vc.view(1, -1, H, D).permute(0, 2, 1, 3).contiguous()
        ref = fp32_ref_chunked(qh, kh, vh)
        outs = {}
        for impl, fn in [
            ("r0_public_subquad", lambda: run_r0(qc, kc, vc, H)[0]),
            ("a7_v1_T0", lambda: run_a7(qc, kc, vc, H, "T0")),
            ("a7_strict_T4", lambda: run_a7(qc, kc, vc, H, "T4")),
            ("a7_perf_T7", lambda: run_a7(qc, kc, vc, H, "T7")),
        ]:
            outs[impl] = fn()
            rep = numeric_report(to_head_layout(outs[impl], H), ref)
            append(a.out, {"rec": "numeric", "wp": wp, "impl": impl, **rep, "ts": ts()})
        append(a.out, {"rec": "bitwise_anchor", "wp": wp,
                       "strict_vs_v1": bitwise_ratio(outs["a7_strict_T4"], outs["a7_v1_T0"]),
                       "perf_vs_v1": bitwise_ratio(outs["a7_perf_T7"], outs["a7_v1_T0"]), "ts": ts()})
        del ref, outs, qh, kh, vh
        torch.cuda.empty_cache()
        for name, fn in [
            ("r0_a", lambda: run_r0(qc, kc, vc, H)),
            ("a7_strict_T4", lambda: run_a7(qc, kc, vc, H, "T4")),
            ("a7_perf_T7", lambda: run_a7(qc, kc, vc, H, "T7")),
            ("r0_b", lambda: run_r0(qc, kc, vc, H)),
        ]:
            samples = bench(lambda: fn(), warmup=10, iters=30)
            append(a.out, {"rec": "perf", "mode": "repro", "proc": 99, "wp": wp,
                           "impl": name, **stats(samples), "ts": ts()})
        del qc, kc, vc
        torch.cuda.empty_cache()
    append(a.out, {"rec": "run_end", "ts": ts(), "free_end": free_mib()})
    print("REPRO_OK")

if __name__ == "__main__":
    main()
