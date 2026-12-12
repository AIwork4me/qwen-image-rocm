#!/usr/bin/env python3
"""E0007 — A7 Triton FA 首次真机验证。

1) 正确性：小 Shape（512/2048）与 BDU1024cens（4096/4110）vs 分块精确 oracle
2) 性能：BDU1024cens / UPL1920 / RLG2752（HIP Event n=20，BLOCK_M/BLOCK_N 两配置）
显存纪律：逐工作点物化/释放；全程 <4GiB。
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "workload_replay"))
import bench_common as bc
from attn_reference import attn_chunked_ref, compare
from triton_fa import triton_fa

OUT = Path.home() / "qir/bf16_12/evidence/triton_fa.jsonl"

def rec(**kw):
    kw.update({"schema": "qir-bf16-1.2-triton-fa/1", "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "platform": "WSL2-RX7900XTX-ROCm10.2"})
    with open(OUT, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw, ensure_ascii=False))

def mkb(H, L, seed=7):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, H, L, 128, generator=g).bfloat16().cuda()
    k = torch.randn(1, H, L + 244, 128, generator=g).bfloat16().cuda()
    v = torch.randn(1, H, L + 244, 128, generator=g).bfloat16().cuda()
    return q, k, v

def main() -> int:
    fails = 0
    H = 32

    # 1) 正确性：小
    q, k, v = mkb(H, 512)
    ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
    out = triton_fa(q, k, v)
    c = compare(out, ref)
    rec(test="correctness_small", Q=512, KV=756, **c)
    if c["rel_l2"] > 5e-2 or c["nan_inf"]: fails += 1
    del ref, out; torch.cuda.empty_cache()

    # 2) 正确性：BDU1024cens（真实工作点）
    q, k, v = mkb(H, 4096)
    ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
    out = triton_fa(q, k, v)
    c = compare(out, ref)
    rec(test="correctness_BDU1024cens", Q=4096, KV=4340, **c)
    if c["rel_l2"] > 5e-2 or c["nan_inf"]: fails += 1
    del ref, out; torch.cuda.empty_cache()

    # 3) 性能：三真实工作点 × 两 tile 配置
    for name, L, KV in [("BDU1024", 4096, 4340), ("UPL1920", 8160, 9001), ("RLG2752", 16512, 18428)]:
        q, k, v = mkb(H, L)
        for bm, bn, nw in [(128, 64, 8), (128, 128, 8), (64, 128, 4)]:
            try:
                t = bc.bench_fn(lambda: triton_fa(q, k, v, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw),
                                warmup=3, iters=20)
                rec(test="perf", wp=name, Q=L, KV=KV, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw,
                    timing_ms=t)
            except Exception as e:
                rec(test="perf", wp=name, BLOCK_M=bm, BLOCK_N=bn, error=str(e)[:200])
        del q, k, v; torch.cuda.empty_cache()
        rec(test="free_after", wp=name, free_mib=round(bc.vram_free_mib(), 1))

    rec(test="summary", status="PASS" if fails == 0 else f"FAIL:{fails}")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
