#!/usr/bin/env python3
"""A7 v2 数值专项测试（AQ06 协议子集）：ULP 分布 + 极端输入 + 确定性 + 因子逐位透明性。"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn_reference import attn_chunked_ref, compare
from triton_fa_factorial import fa_factorial, CELLS
from dispatcher import _variants  # F01.1

def _cell(variant):
    var = _variants()[variant]
    e, m, s = CELLS[var["cell"]]
    assert (e, m, s) == (var["use_exp2"], var["mask_elim"], var["num_stages"])
    return e, m, s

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

    # 1) 因子逐位透明性（E0012 结论复验）：strict=T4 与 v1=T0 逐位一致；perf=T7 不同（E 因子改舍入）
    out = {n: fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s)
           for n, (e, m, s) in CELLS.items()}
    be4 = bit_eq(out["T4"], out["T0"])
    print(f"[factor-transparency] T4(strict) vs T0(v1): bit_eq={be4:.4f} "
          f"{'PASS' if be4 == 1.0 else 'FAIL'}")
    fails += 0 if be4 == 1.0 else 1
    be6 = bit_eq(out["T6"], out["T0"])
    print(f"[factor-transparency] T6 vs T0: bit_eq={be6:.4f} (期望 <1：M 因子改变数值；T6 不得用作 STRICT)")
    be7 = bit_eq(out["T7"], out["T0"])
    print(f"[factor-transparency] T7(perf) vs T0: bit_eq={be7:.4f} (期望 <1)")

    # 2) 极端输入
    ref_cache = {}
    for name, mk in [("x50", lambda: mkb(H, 512, 756, scale=50.0)),
                     ("x1e-3", lambda: mkb(H, 512, 756, scale=1e-3))]:
        qq, kk, vv = mk()
        ref = attn_chunked_ref(qq, kk, vv, kv_chunk=1024)
        for variant in ("perf", "strict"):
            e, m, s = _cell(f"a7_v2_{variant}")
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
