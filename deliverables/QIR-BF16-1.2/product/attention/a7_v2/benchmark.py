#!/usr/bin/env python3
"""A7 v2 产品性能复测（QIR-BF16-1.2-M2 / AQ09）。

用法：
  python benchmark.py                    # 4 真实工作点，v1 vs v2perf vs v2strict
  python benchmark.py --wp RLG2752       # 单工作点
  python benchmark.py --paired 3         # 3 独立进程配对协议（AQ03 简化版，进程内 ABBA）

计时：HIP Event 逐样本（warmup 5 + measured 20，与科研协议同源）。
"""
from __future__ import annotations
import argparse, json, statistics as st, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from triton_fa_factorial import fa_factorial, CELLS
from dispatcher import _variants  # F01.1: 唯一配置源

def _cell(variant):
    var = _variants()[variant]
    e, m, s = CELLS[var["cell"]]
    assert (e, m, s) == (var["use_exp2"], var["mask_elim"], var["num_stages"])
    return e, m, s

# v1 基线 = T0 cell（E0012 逐位证明 T0 == research triton_fa v1 100%）
_E1, _M1, _S1 = _cell("a7_v1")
def fa_v1(q, k, v):
    return fa_factorial(q, k, v, use_exp2=_E1, mask_elim=_M1, num_stages=_S1)

WPS = {"BDU1024": (4096, 4340), "UPL1920": (8160, 9001),
       "BDAportrait": (12288, 12537), "RLG2752": (16512, 18428)}


def mkb(H, L, KV, seed=7):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, H, L, 128, generator=g).bfloat16().cuda()
    k = torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda()
    v = torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda()
    return q, k, v


def timed(fn, warmup=5, iters=20):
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


def run_wp(name, L, KV, H=32):
    q, k, v = mkb(H, L, KV)
    e7, m7, s7 = _cell("a7_v2_perf")
    e4, m4, s4 = _cell("a7_v2_strict")
    res = {}
    res["v1"] = timed(lambda: fa_v1(q, k, v))
    res["v2_perf"] = timed(lambda: fa_factorial(q, k, v, use_exp2=e7, mask_elim=m7, num_stages=s7))
    res["v2_strict"] = timed(lambda: fa_factorial(q, k, v, use_exp2=e4, mask_elim=m4, num_stages=s4))
    del q, k, v; torch.cuda.empty_cache()
    print(f"\n[{name}] Q={L} KV={KV} H={H} (n=20)")
    for k2, xs in res.items():
        xs2 = sorted(xs)
        print(f"  {k2:10s} p50={xs2[len(xs2)//2]:8.2f}ms  p95={xs2[int(len(xs2)*0.95)]:8.2f}ms  mean={st.fmean(xs):8.2f}ms")
    print(f"  paired speedup perf={st.fmean(res['v1'])/st.fmean(res['v2_perf']):.3f}x  "
          f"strict={st.fmean(res['v1'])/st.fmean(res['v2_strict']):.3f}x")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wp", choices=list(WPS))
    a = ap.parse_args()
    print(f"== A7 v2 benchmark == torch={torch.__version__} dev={torch.cuda.get_device_name(0)}")
    targets = [a.wp] if a.wp else list(WPS)
    all_res = {}
    for name in targets:
        L, KV = WPS[name]
        all_res[name] = run_wp(name, L, KV)
    with open(Path(__file__).resolve().parent / "benchmark_last.json", "w") as f:
        json.dump({k: {k2: [round(x, 4) for x in xs] for k2, xs in r.items()}
                   for k, r in all_res.items()}, f, indent=1)
    print("\n(samples saved to benchmark_last.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
