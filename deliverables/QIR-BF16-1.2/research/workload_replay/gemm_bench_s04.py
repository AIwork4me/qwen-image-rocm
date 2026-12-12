#!/usr/bin/env python3
"""S04 GEMM 对照运行器：G0(torch.mm) / G4(TunableOp, 经环境变量启用)。

用法：
  venv/bin/python gemm_bench_s04.py --exp E0003 --backend g0 \
      --plan 1024x1024:numeric --plan 1920x1088:perf
计划语法: <res>:<numeric|perf>[:<role1,role2,...>]
默认 roles: dit.attn.to_q.img,dit.ffn.gate_up.img,dit.ffn.down.img
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_common as bc

DEFAULT_ROLES = ["dit.attn.to_q.img", "dit.ffn.gate_up.img", "dit.ffn.down.img"]

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--backend", choices=["g0", "g4"], required=True)
    ap.add_argument("--plan", action="append", required=True)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out_path = Path(a.out or os.path.expanduser("~/qir/bf16_12/evidence/gemm_bench.jsonl"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    backend_desc = {"g0": "torch.mm (product-equivalent, hipBLASLt default algo)",
                    "g4": f"torch.mm + TunableOp={os.environ.get('PYTORCH_TUNABLEOP_ENABLED','?')}"}[a.backend]

    print(f"[{a.exp}] backend={backend_desc} free={bc.vram_free_mib():.0f}MiB")
    fails = 0
    for plan in a.plan:
        parts = plan.split(":")
        res, mode = parts[0], parts[1]
        roles = parts[2].split(",") if len(parts) > 2 else DEFAULT_ROLES
        for role in roles:
            M, N, K = bc.gemm_shape(role, res)
            a_t, b_t = bc.make_bf16_d2(M, N, K)
            y = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")

            def run():
                torch.mm(a_t, b_t.t(), out=y)

            timing = bc.bench_fn(run, a.warmup, a.iters)
            tf = {k: round(bc.gemm_tflops(M, N, K, v), 2) for k, v in
                  (("p50", timing["p50"]), ("mean", timing["mean"]))}
            numeric = None
            if mode == "numeric":
                ref = bc.fp32_reference(a_t, b_t)
                numeric = bc.numeric_report(y, ref)
                del ref
                if numeric["rel_l2"] > 0.05 or numeric["nan_inf"]:
                    fails += 1
            rec = bc.result_record(a.exp, "gemm", a.backend,
                                   {"role": role, "M": M, "N": N, "K": K, "layout": "NT"},
                                   timing, numeric,
                                   {"tflops": tf, "res": res, "mode": mode,
                                    "backend_desc": backend_desc,
                                    "free_after_mib": round(bc.vram_free_mib(), 1)})
            bc.append_jsonl(out_path, rec)
            print(f"  {role} {res} M{M}xN{N}xK{K}: p50={timing['p50']:.3f}ms "
                  f"tflops_p50={tf['p50']} {'rel_l2=%.2e' % numeric['rel_l2'] if numeric else '(perf)'}")
            bc.free_and_report([a_t, b_t, y])
    print(f"[{a.exp}] DONE fails={fails}")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
