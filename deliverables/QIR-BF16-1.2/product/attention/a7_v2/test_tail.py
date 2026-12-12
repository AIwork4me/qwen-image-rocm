#!/usr/bin/env python3
"""A7 v2 尾块专项测试（AQ07 协议子集）：KV%64 ∈ {0,1,63} + 真实工作点天然尾 + 前缀变体。"""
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

def mkb(H, L, KV, seed=7):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, H, L, 128, generator=g).bfloat16().cuda(),
            torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda(),
            torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda())

def main() -> int:
    fails = 0
    H = 8
    cases = [(256, kv) for kv in (1024, 1025, 1087)]          # KV%64 = 0,1,63
    cases += [(1024, 1024 + d) for d in (14, 216, 244, 841)]  # 前缀变体
    cases += [(256, 4100)]                                     # 历史专项点
    for variant in ("perf", "strict"):
        e, m, s = _cell(f"a7_v2_{variant}")
        for L, KV in cases:
            q, k, v = mkb(H, L, KV)
            ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
            c = compare(fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s), ref)
            ok = c["rel_l2"] < 5e-3 and c["nan_inf"] == 0
            print(f"[{variant} Q={L} KV={KV} (%64={KV % 64})] rel_l2={c['rel_l2']:.2e} nan={c['nan_inf']} {'PASS' if ok else 'FAIL'}")
            fails += 0 if ok else 1
            del ref, q, k, v; torch.cuda.empty_cache()
    print(f"== tail tests: {'PASS' if fails == 0 else f'FAIL:{fails}'} ==")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
