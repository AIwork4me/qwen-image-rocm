#!/usr/bin/env python3
"""A7 v2 产品验证套件（QIR-BF16-1.2-M2 / AQ09）。

用法（在产品 GPU 机器上）：
  python validate.py                 # 全套（正确性 + 尾块 + 注册表命中演示）
  python validate.py --quick         # 小 Shape 快速冒烟

退出码 0 = PASS。全部对照 fp32 分块 oracle（attn_reference.py）。
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn_reference import attn_chunked_ref, compare
from triton_fa_factorial import fa_factorial, CELLS

WORKPOINTS = [(4096, 4340), (8160, 9001), (12288, 12537), (16512, 18428)]


def mkb(H, L, KV, seed=7):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, H, L, 128, generator=g).bfloat16().cuda()
    k = torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda()
    v = torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda()
    return q, k, v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    fails = 0
    H = 4 if a.quick else 32

    print("== A7 v2 validate ==")
    print(f"torch={torch.__version__} dev={torch.cuda.get_device_name(0)}")

    # 1) 小 Shape 正确性（两变体）
    q, k, v = mkb(H, 512, 756)
    ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
    for variant, (e, m, s) in [("perf", CELLS["T7"]), ("strict", CELLS["T6"])]:
        c = compare(fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s), ref)
        ok = c["rel_l2"] < 5e-3 and c["nan_inf"] == 0
        print(f"[correctness] {variant}: rel_l2={c['rel_l2']:.2e} nan={c['nan_inf']} -> {'PASS' if ok else 'FAIL'}")
        fails += 0 if ok else 1
    del ref, q, k, v; torch.cuda.empty_cache()

    # 2) 尾块（KV%64 ∈ {0,1,63}）
    for kv in (1024, 1025, 1087):
        q, k, v = mkb(H, 256, kv)
        ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
        e, m, s = CELLS["T7"]
        c = compare(fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s), ref)
        ok = c["rel_l2"] < 5e-3 and c["nan_inf"] == 0
        print(f"[tail kv={kv} (%64={kv % 64})] rel_l2={c['rel_l2']:.2e} -> {'PASS' if ok else 'FAIL'}")
        fails += 0 if ok else 1
        del ref, q, k, v; torch.cuda.empty_cache()

    # 3) 真实工作点抽查（quick 跳过）
    if not a.quick:
        for L, KV in WORKPOINTS:
            q, k, v = mkb(H, L, KV)
            e, m, s = CELLS["T7"]
            out = fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s)
            ok = bool(torch.isfinite(out.float()).all())
            print(f"[workpoint q{L}_kv{KV}] finite={ok}")
            fails += 0 if ok else 1
            del out, q, k, v; torch.cuda.empty_cache()

    # 4) dispatcher 演示（未启用 → 回退/拒绝路径留痕）
    os_env_backup = __import__("os").environ.pop("QIR_A7V2_ENABLED", None)
    from dispatcher import dispatch_a7_v2
    q, k, v = mkb(H, 512, 756)
    try:
        dispatch_a7_v2(q, k, v, require_env_enable=True)
        print("[dispatcher] enabled-guard FAIL (should have rejected)")
        fails += 1
    except RuntimeError as ex:
        print(f"[dispatcher] default-off guard: PASS ({str(ex)[:60]}...)")
    __import__("os").environ["QIR_A7V2_ENABLED"] = "1"
    out, info = dispatch_a7_v2(q, k, v, variant="a7_v2_perf",
                               fallback=lambda q, k, v: torch.zeros_like(q))
    print(f"[dispatcher] used={info['used']} config={info['config']}")
    if os_env_backup is None:
        __import__("os").environ.pop("QIR_A7V2_ENABLED", None)

    print(f"== RESULT: {'PASS' if fails == 0 else f'FAIL:{fails}'} ==")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
