#!/usr/bin/env bash
# PT05/N02 — F0 vs A7 v2 同机 A/B（需孟总产品机 + F0 路径挂钩）
#
# 用法（两种模式）:
#   模式 A（kernel 层，无需产品）:
#     ./native_linux_benchmark.sh kernel
#   模式 B（F0 A/B，需提供 F0 挂钩 python 文件，暴露 f0_attention(q,k,v)->out）:
#     QIR_F0_HOOK=/path/to/f0_hook.py ./native_linux_benchmark.sh f0ab
set -u
DIR="$(cd "$(dirname "$0")/../../product/attention/a7_v2" && pwd)"
PY=${QIR_PY:-python3}
MODE=${1:-kernel}
cd "$DIR"
case "$MODE" in
  kernel) exec $PY benchmark.py ;;
  f0ab)
    if [ -z "${QIR_F0_HOOK:-}" ] || [ ! -f "${QIR_F0_HOOK}" ]; then
      echo "ERROR: 模式 f0ab 需要 QIR_F0_HOOK=<孟总 F0 挂钩文件（暴露 f0_attention(q,k,v)）>"
      exit 2
    fi
    $PY - "$QIR_F0_HOOK" <<'PYX'
import importlib.util, sys, statistics as st, torch
sys.path.insert(0, ".")
from triton_fa_factorial import fa_factorial, CELLS
spec = importlib.util.spec_from_file_location("f0_hook", sys.argv[1])
f0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f0)
WPS = {"BDU1024": (4096, 4340), "UPL1920": (8160, 9001),
       "BDAportrait": (12288, 12537), "RLG2752": (16512, 18428)}
def mkb(H, L, KV, seed=7):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, H, L, 128, generator=g).bfloat16().cuda(),
            torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda(),
            torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda())
def timed(fn, w=5, n=20):
    for _ in range(w): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    xs = []
    for _ in range(n):
        s.record(); fn(); e.record(); torch.cuda.synchronize(); xs.append(s.elapsed_time(e))
    return xs
e7, m7, s7 = CELLS["T7"]
print(f"{'workpoint':12s} {'F0 p50':>9s} {'A7v2 p50':>9s} {'speedup':>8s}  numeric(rel_l2 vs fp32 ref)")
for name, (L, KV) in WPS.items():
    q, k, v = mkb(32, L, KV)
    xf = timed(lambda: f0.f0_attention(q, k, v))
    xa = timed(lambda: fa_factorial(q, k, v, use_exp2=e7, mask_elim=m7, num_stages=s7))
    of, oa = f0.f0_attention(q, k, v), fa_factorial(q, k, v, use_exp2=e7, mask_elim=m7, num_stages=s7)
    ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    rl = ((oa.float() - ref).norm() / ref.norm()).item()
    p = lambda xs: sorted(xs)[len(xs)//2]
    print(f"{name:12s} {p(xf):9.2f} {p(xa):9.2f} {p(xf)/p(xa):8.3f}x  {rl:.2e}")
    del q, k, v, of, oa, ref; torch.cuda.empty_cache()
PYX
    ;;
  *) echo "usage: $0 [kernel|f0ab]"; exit 1 ;;
esac
