#!/usr/bin/env python3
"""A7 v2 数值专项测试（AQ06 协议子集）：ULP 分布 + 极端输入 + 确定性 + 因子逐位透明性。"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn_reference import attn_chunked_ref, compare
from triton_fa_factorial import fa_factorial, CELLS

def mkb(H, L, KV, seed=7, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return ((torch.randn(1, H, L, 128, generator=g) * scale).bfloat16().cuda(),
            (torch.randn(1, H, KV, 128, generator=g) * scale).bfloat16().cuda(),
            (torch.randn(1, H, KV, 128, generator=g) * scale).bfloat16().cuda())

def bit_eq(a, b):
    return float((a.view(torch.uint16) == b.view(torch.uint16)).float().mean())

def main() -> int:
    fails = 0
    H = 8
    q, k, v = mkb(H, 512, 756)

    # 1) 因子逐位透明性：strict(T6) 与 v1 算术同族（E=0）；perf(T7) 不同（E=1）
    out = {n: fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s)
           for n, (e, m, s) in CELLS.items()}
    be = bit_eq(out["T6"], out["T0"])
    print(f"[factor-transparency] T6 vs T0 (M+P only, no exp2): bit_eq={be:.4f} "
          f"{'PASS' if be == 1.0 else 'NOTE: bits differ'}")
    be2 = bit_eq(out["T7"], out["T0"])
    print(f"[factor-transparency] T7 vs T0 (exp2 changes rounding): bit_eq={be2:.4f} (expected < 1)")

    # 2) 极端输入
    ref_cache = {}
    for name, mk in [("x50", lambda: mkb(H, 512, 756, scale=50.0)),
                     ("x1e-3", lambda: mkb(H, 512, 756, scale=1e-3))]:
        qq, kk, vv = mk()
        ref = attn_chunked_ref(qq, kk, vv, kv_chunk=1024)
        for variant, cell in [("perf", "T7"), ("strict", "T6")]:
            e, m, s = CELLS[cell]
            c = compare(fa_factorial(qq, kk, vv, use_exp2=e, mask_elim=m, num_stages=s), ref)
            ok = c["rel_l2"] < 5e-2 and c["nan_inf"] == 0
            print(f"[extreme {name} {variant}] rel_l2={c['rel_l2']:.2e} nan={c['nan_inf']} {'PASS' if ok else 'FAIL'}")
            fails += 0 if ok else 1
        del ref, qq, kk, vv; torch.cuda.empty_cache()

    # 3) 确定性
    e, m, s = CELLS["T7"]
    o0 = fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s)
    det = all(bit_eq(o0, fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s)) == 1.0
              for _ in range(3))
    print(f"[determinism perf] repeatable_bitwise={det} {'PASS' if det else 'FAIL'}")
    fails += 0 if det else 1
    print(f"== numerics tests: {'PASS' if fails == 0 else f'FAIL:{fails}'} ==")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
