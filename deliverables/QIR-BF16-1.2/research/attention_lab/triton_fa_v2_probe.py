#!/usr/bin/env python3
"""E0008 — A7 v2 消融：v1 vs v2（exp2+免掩码+stages）× tile 配置 × 三工作点 + 正确性。"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "workload_replay"))
import bench_common as bc
from attn_reference import attn_chunked_ref, compare
from triton_fa import triton_fa as fa_v1
from triton_fa_v2 import triton_fa_v2 as fa_v2

OUT = Path.home() / "qir/bf16_12/evidence/triton_fa_v2.jsonl"

def rec(**kw):
    kw.update({"schema": "qir-bf16-1.2-triton-fa-v2/1", "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "platform": "WSL2-RX7900XTX-ROCm10.2"})
    with open(OUT, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw, ensure_ascii=False)[:220])

def mkb(H, L, KV, seed=7):
    """显式 KV（历史真实工作点：4340/9001/18428）。"""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, H, L, 128, generator=g).bfloat16().cuda()
    k = torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda()
    v = torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda()
    return q, k, v

CONFIGS = [
    # (BM, BN, warps, stages)
    (128, 64, 8, 2),   # v1 等价配置（v2 语义）
    (128, 64, 8, 3),
    (128, 64, 8, 4),
    (64, 64, 4, 3),
    (128, 32, 8, 3),
    (256, 64, 8, 3),
]

def main() -> int:
    fails = 0
    H = 32

    # 正确性（v2 全部配置 vs oracle，小 Shape）
    q, k, v = mkb(H, 512, 756)
    ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
    for cfg in CONFIGS:
        bm, bn, nw, ns = cfg
        try:
            c = compare(fa_v2(q, k, v, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=ns), ref)
            rec(test="correctness_v2", cfg=cfg, **c)
            if c["rel_l2"] > 5e-2 or c["nan_inf"]: fails += 1
        except Exception as e:
            rec(test="correctness_v2", cfg=cfg, error=str(e)[:150]); fails += 1
    del ref; torch.cuda.empty_cache()

    # 性能：v1 基线 + v2 配置扫描
    for name, L, KV in [("BDU1024", 4096, 4340), ("UPL1920", 8160, 9001), ("RLG2752", 16512, 18428)]:
        q, k, v = mkb(H, L, KV)
        t = bc.bench_fn(lambda: fa_v1(q, k, v), 3, 20)
        rec(test="perf_v1", wp=name, Q=L, KV=KV, timing_ms=t)
        for cfg in CONFIGS:
            bm, bn, nw, ns = cfg
            try:
                t = bc.bench_fn(lambda: fa_v2(q, k, v, BLOCK_M=bm, BLOCK_N=bn,
                                              num_warps=nw, num_stages=ns), 3, 20)
                rec(test="perf_v2", wp=name, cfg=cfg, timing_ms={k2: t[k2] for k2 in ("p50", "p95", "mean", "std", "min")})
            except Exception as e:
                rec(test="perf_v2", wp=name, cfg=cfg, error=str(e)[:150])
        del q, k, v; torch.cuda.empty_cache()

    # 尾块正确性专项：KV_len 非 BLOCK_N 整数倍（BDU 4340 = 67×64+52 已天然覆盖；再加 KV=4100）
    q, k, v = mkb(H, 256, 4100)
    k2 = k[:, :, :4100, :].contiguous(); v2 = v[:, :, :4100, :].contiguous()
    ref = attn_chunked_ref(q, k2, v2, kv_chunk=1024)
    c = compare(fa_v2(q, k2, v2), ref)
    rec(test="tail_correctness", Q=256, KV=4100, **c)
    if c["rel_l2"] > 5e-2 or c["nan_inf"]: fails += 1

    rec(test="summary", status="PASS" if fails == 0 else f"FAIL:{fails}")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
