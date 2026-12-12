#!/usr/bin/env python3
"""E0010 — AQ03 独立进程统计复验（QIR-BF16-1.2-M2）。单进程实例（由 job 脚本串行调 3 次）。

用法: aq03_stat_probe.py --proc N --order ABBA|BAAB

候选：A = v1 (128,64,8w,2s) 基线；B = v2 冠军 (128,64,8w,3s)。
协议（任务书 AQ03）：
- 每进程每候选每工作点 5 warmup + 20 measured（拆 ABBA/BAAB 两半块交错，控时钟漂移）；
- 独立 TRITON_CACHE_DIR → 真·冷编译时间可测（每次进程全新编译）；
- 记录：torch/triton 导入时间（冷初始化）、冷编译、逐样本 HIP Event、峰值显存、
  进程内 P50/P95；总体统计与配对加速比由 aq03_analyze.py 跨进程聚合。
原始样本落盘 ~/qir/bf16_12/evidence/aq03_stat_p{N}.jsonl。
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "workload_replay"))
import bench_common as bc
from triton_fa import triton_fa as fa_v1
from triton_fa_v2 import triton_fa_v2 as fa_v2

OUT = Path.home() / "qir/bf16_12/evidence"
WORKPOINTS = [
    ("BDU1024", 4096, 4340),
    ("UPL1920", 8160, 9001),
    ("BDAportrait", 12288, 12537),
    ("RLG2752", 16512, 18428),
]

def rec(fh, **kw):
    kw.update({"schema": "qir-bf16-1.2-aq03-stat/1",
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "platform": "WSL2-RX7900XTX-ROCm10.2"})
    fh.write(json.dumps(kw) + "\n"); fh.flush()
    print(json.dumps(kw, ensure_ascii=False)[:180])

def mkb(H, L, KV, seed=7):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, H, L, 128, generator=g).bfloat16().cuda()
    k = torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda()
    v = torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda()
    return q, k, v

def timed_block(fn, warmup, iters):
    """HIP Event 逐样本；返回样本列表。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    xs = []
    for _ in range(iters):
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        xs.append(s.elapsed_time(e))
    return xs

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", type=int, required=True)
    ap.add_argument("--order", choices=["ABBA", "BAAB"], required=True)
    a = ap.parse_args()

    t_import_end = time.perf_counter()  # 进程启动到 torch+kernel 导入完成
    import triton
    fh = open(OUT / f"aq03_stat_p{a.proc}.jsonl", "a")

    dev = torch.cuda.get_device_properties(0)
    rec(fh, test="proc_meta", proc=a.proc, order=a.order,
        torch=torch.__version__, triton=__import__("triton").__version__,
        gpu=f"{dev.name}", import_wall_s=round(t_import_end, 2),
        triton_cache_dir=os.environ.get("TRITON_CACHE_DIR", "default"),
        free_vram_start_mib=round(bc.vram_free_mib(), 1))

    H = 32
    cand = {
        "A": lambda q, k, v: fa_v1(q, k, v),
        "B": lambda q, k, v: fa_v2(q, k, v, num_stages=3),
    }

    # 真·冷编译时间（每候选小 Shape 首调用，全新缓存目录）
    qs, ks, vs = mkb(H, 512, 756)
    for cname, fn in cand.items():
        t0 = time.perf_counter()
        fn(qs, ks, vs); torch.cuda.synchronize()
        rec(fh, test="cold_compile", proc=a.proc, cand=cname,
            cold_first_call_s=round(time.perf_counter() - t0, 3))
    del qs, ks, vs; torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    for wp_name, L, KV in WORKPOINTS:
        q, k, v = mkb(H, L, KV)
        blocks = [c for c in a.order] + [c for c in a.order[::-1]]  # ABBA -> A,B,B,A
        seen = set()
        for bi, cname in enumerate(blocks):
            fn = lambda f=cand[cname], q=q, k=k, v=v: f(q, k, v)
            if cname not in seen:           # 首出现：5 warmup + 10 measured
                xs = timed_block(fn, 5, 10); seen.add(cname)
            else:                            # 次出现：10 measured（时钟已热）
                xs = timed_block(fn, 0, 10)
            rec(fh, test="block", proc=a.proc, wp=wp_name, Q=L, KV=KV,
                cand=cname, block=bi, samples=[round(x, 6) for x in xs])
        del q, k, v; torch.cuda.empty_cache()
        rec(fh, test="wp_done", proc=a.proc, wp=wp_name,
            peak_alloc_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
            free_vram_mib=round(bc.vram_free_mib(), 1))

    rec(fh, test="proc_done", proc=a.proc, status="OK")
    fh.close()
    return 0

if __name__ == "__main__":
    sys.exit(main())
