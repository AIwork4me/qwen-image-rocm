#!/usr/bin/env python3
"""E0009 — AQ04 三因子科学消融（QIR-BF16-1.2-M2）。

因子：E=exp2 scale folding，M=full-tile boundary mask elimination，P=软件流水(num_stages 2→3)。
8 格 T0..T7（triton_fa_factorial.CELLS）× 4 真实工作点（含 AQ07 要求的 BDAportrait）。

协议：
1) 正确性：每格 vs 分块 fp32 oracle（小 Shape + KV=4100 尾块专项）；
2) 忠实性锚定：T0 vs v1、T3 vs v2(2s)、T7 vs v2(3s) 逐位对比（期望 100%）；
3) 性能：每工作点 [v1, v2s2, v2s3, T0..T7] × (3 warmup + 20 measured, HIP Event 逐样本)；
   同批锚点复测用于与 E0007/E0008 桥接（跨进程漂移控制）；
4) 冷编译时间逐配置记录（产品冷启动上下文）。
所有原始样本落盘 ~/qir/bf16_12/evidence/aq04_factorial.jsonl。
"""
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
from triton_fa_factorial import fa_factorial, CELLS

OUT = Path.home() / "qir/bf16_12/evidence/aq04_factorial.jsonl"
WORKPOINTS = [
    ("BDU1024", 4096, 4340),
    ("UPL1920", 8160, 9001),
    ("BDAportrait", 12288, 12537),
    ("RLG2752", 16512, 18428),
]

def rec(**kw):
    kw.update({"schema": "qir-bf16-1.2-aq04-factorial/1",
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "platform": "WSL2-RX7900XTX-ROCm10.2"})
    with open(OUT, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw, ensure_ascii=False)[:200])

def mkb(H, L, KV, seed=7):
    """显式历史 KV；CPU generator 播种 → 跨进程确定性输入（与 E0008 同源）。"""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, H, L, 128, generator=g).bfloat16().cuda()
    k = torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda()
    v = torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda()
    return q, k, v

def bitwise(a: torch.Tensor, b: torch.Tensor) -> dict:
    if a.shape != b.shape:
        return {"bit_eq_rate": 0.0, "mismatch": -1}
    au, bu = a.view(torch.uint16), b.view(torch.uint16)
    eq = (au == bu)
    return {"bit_eq_rate": float(eq.float().mean()), "mismatch": int((~eq).sum())}

def cell_fn(name, q, k, v):
    e, m, s = CELLS[name]
    return lambda: fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s)

def main() -> int:
    fails = 0
    H = 32
    torch.cuda.reset_peak_memory_stats()

    # ---------- 1) 正确性（小 Shape vs oracle）+ 忠实性锚定 ----------
    q, k, v = mkb(H, 512, 756)
    ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
    anchors = {
        "v1": fa_v1(q, k, v),
        "v2s2": fa_v2(q, k, v, num_stages=2),
        "v2s3": fa_v2(q, k, v, num_stages=3),
    }
    anchor_of = {"T0": "v1", "T3": "v2s2", "T7": "v2s3"}
    for name, (e, m, s) in CELLS.items():
        try:
            out = fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s)
            c = compare(out, ref)
            bw = {}
            if name in anchor_of:
                bw = bitwise(out, anchors[anchor_of[name]])
            rec(test="correctness", cell=name, E=e, M=m, stages=s, **c, anchor=anchor_of.get(name), **bw)
            if c["rel_l2"] > 5e-2 or c["nan_inf"]:
                fails += 1
        except Exception as ex:
            rec(test="correctness", cell=name, error=str(ex)[:150]); fails += 1
    del ref, anchors, q, k, v; torch.cuda.empty_cache()

    # 尾块专项（KV=4100 非 BLOCK_N 整数倍）
    q, k, v = mkb(H, 256, 4100)
    ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
    for name, (e, m, s) in CELLS.items():
        try:
            c = compare(fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s), ref)
            rec(test="tail_correctness", cell=name, KV=4100, **c)
            if c["rel_l2"] > 5e-2 or c["nan_inf"]:
                fails += 1
        except Exception as ex:
            rec(test="tail_correctness", cell=name, error=str(ex)[:150]); fails += 1
    del ref, q, k, v; torch.cuda.empty_cache()

    # ---------- 2) 性能：4 工作点 × 11 配置 ----------
    def cold_compile_marker(fn):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
        return time.perf_counter() - t0

    for name, L, KV in WORKPOINTS:
        q, k, v = mkb(H, L, KV)
        cfgs = {}
        cfgs["v1"] = (lambda: fa_v1(q, k, v), {})
        cfgs["v2s2"] = (lambda: fa_v2(q, k, v, num_stages=2), {})
        cfgs["v2s3"] = (lambda: fa_v2(q, k, v, num_stages=3), {})
        for cname in CELLS:
            e, m, s = CELLS[cname]
            cfgs[cname] = (lambda e=e, m=m, s=s: fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s),
                           {"E": e, "M": m, "stages": s})
        for cname, (fn, meta) in cfgs.items():
            try:
                t_cold = cold_compile_marker(fn)   # 首调用含编译（同 constexpr 已编译则≈纯运行）
                t = bc.bench_fn(fn, 3, 20)
                rec(test="perf", wp=name, Q=L, KV=KV, cfg=cname, **meta,
                    cold_first_call_s=round(t_cold, 3),
                    timing_ms={k2: t[k2] for k2 in ("p50", "p95", "mean", "std", "min")})
            except Exception as ex:
                rec(test="perf", wp=name, cfg=cname, error=str(ex)[:150]); fails += 1
        rec(test="free_after", wp=name, free_mib=round(bc.vram_free_mib(), 1))
        del q, k, v; torch.cuda.empty_cache()

    rec(test="summary", status="PASS" if fails == 0 else f"FAIL:{fails}",
        peak_alloc_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
