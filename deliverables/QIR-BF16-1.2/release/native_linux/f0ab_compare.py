#!/usr/bin/env python3
"""F01.3 — F0 vs A7 对照工具（Native Linux，孟总产品机执行）。

对照矩阵（全部 vs 有界分块 fp32 参考，绝不物化完整 Score）：
  F0 vs A7 v1 / F0 vs A7 STRICT / F0 vs A7 PERF（rel_l2 + max_abs + 逐位一致率）
  A7 STRICT vs A7 v1（逐位，预期 100%）
  各候选 vs 有界 fp32 oracle（attn_reference.attn_chunked_ref）

F0 经可注入 Reference Adapter 进入：环境变量 QIR_F0_HOOK 指向的 python 文件需暴露
  f0_attention(q, k, v) -> out        # [1,H,L,128] bf16 cuda
无 F0 时 --self-test 使用内部 stand-in 适配器（显式标注 NOT_F0，仅验证工具链，
不得作为 F0 等价证据；输出 CUSTOMER_F0_EQUIVALENCE = NOT_RUN）。
"""
from __future__ import annotations
import importlib.util, json, os, statistics as st, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
PKG = HERE.parent.parent / "product" / "attention" / "a7_v2"
sys.path.insert(0, str(PKG))

from attn_reference import attn_chunked_ref, compare, materialized_score_mib  # 有界参考
from triton_fa_factorial import fa_factorial, CELLS
from dispatcher import _variants

WPS = {"BDU1024": (4096, 4340), "UPL1920": (8160, 9001),
       "BDAportrait": (12288, 12537), "RLG2752": (16512, 18428)}


def _cell(variant):
    var = _variants()[variant]
    e, m, s = CELLS[var["cell"]]
    return e, m, s


def mkb(H, L, KV, seed=7):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, H, L, 128, generator=g).bfloat16().cuda(),
            torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda(),
            torch.randn(1, H, KV, 128, generator=g).bfloat16().cuda())


def bit_eq(a, b):
    return float((a.view(torch.uint16) == b.view(torch.uint16)).float().mean())


def timed(fn, w=5, n=20):
    for _ in range(w):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    xs = []
    for _ in range(n):
        s.record(); fn(); e.record(); torch.cuda.synchronize(); xs.append(s.elapsed_time(e))
    return xs


def not_f0_adapter(q, k, v):
    """stand-in：SDPA MATH 有界路径（物化上界超限时分块参考兜底）。显式 NOT_F0。"""
    from attn_reference import sdpa_math_bounded
    out = sdpa_math_bounded(q.float(), k.float(), v.float())
    if out is None:
        out = attn_chunked_ref(q, k, v)
    return out.to(q.dtype)


def load_f0():
    hook = os.environ.get("QIR_F0_HOOK", "")
    if hook and os.path.isfile(hook):
        spec = importlib.util.spec_from_file_location("f0_hook", hook)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "f0_attention"):
            raise SystemExit(f"F0 hook {hook} 未暴露 f0_attention(q,k,v)")
        return mod.f0_attention, "F0_INJECTED"
    return not_f0_adapter, "NOT_F0_SELF_TEST"


def main():
    self_test = "--self-test" in sys.argv
    if self_test:
        os.environ.pop("QIR_F0_HOOK", None)
    f0, f0_kind = load_f0()
    e1, m1, s1 = _cell("a7_v1")
    e4, m4, s4 = _cell("a7_v2_strict")
    e7, m7, s7 = _cell("a7_v2_perf")
    rows = []
    print(f"== F0 A/B compare == adapter={f0_kind} torch={torch.__version__} "
          f"dev={torch.cuda.get_device_name(0)}")
    if f0_kind != "F0_INJECTED":
        print("!! NOT_F0 适配器仅为工具自测；CUSTOMER_F0_EQUIVALENCE = NOT_RUN")
    for name, (L, KV) in WPS.items():
        q, k, v = mkb(32, L, KV)
        ref = attn_chunked_ref(q, k, v, kv_chunk=1024)      # 有界分块 fp32 参考
        outs = {
            "f0": f0(q, k, v),
            "a7_v1": fa_factorial(q, k, v, use_exp2=e1, mask_elim=m1, num_stages=s1),
            "a7_strict": fa_factorial(q, k, v, use_exp2=e4, mask_elim=m4, num_stages=s4),
            "a7_perf": fa_factorial(q, k, v, use_exp2=e7, mask_elim=m7, num_stages=s7),
        }
        r = {"workpoint": name, "Q": L, "KV": KV}
        for cand in ("a7_v1", "a7_strict", "a7_perf"):
            c = compare(outs[cand], ref)
            r[f"{cand}_vs_oracle"] = c
            r[f"f0_vs_{cand}"] = compare(outs["f0"], outs[cand]) | {
                "bit_eq": bit_eq(outs["f0"], outs[cand])}
        r["strict_vs_v1_bitwise"] = bit_eq(outs["a7_strict"], outs["a7_v1"])
        if f0_kind == "F0_INJECTED":
            tf = timed(lambda: f0(q, k, v))
            r["f0_p50_ms"] = sorted(tf)[len(tf)//2]
        for cand in ("a7_v1", "a7_strict", "a7_perf"):
            xs = timed(lambda fn=outs[cand], c=cand: _rerun(c, q, k, v))
            r[f"{cand}_p50_ms"] = sorted(xs)[len(xs)//2]
        rows.append(r)
        print(f"[{name}] strict_vs_v1_bitwise={r['strict_vs_v1_bitwise']:.4f} "
              f"perf_vs_oracle_rel_l2={r['a7_perf_vs_oracle']['rel_l2']:.2e}")
        del q, k, v, ref, outs
        torch.cuda.empty_cache()
    report = {"schema": "qir-bf16-1.2-final/f0ab-compare/1",
              "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "adapter_kind": f0_kind,
              "customer_f0_equivalence": "NOT_RUN" if f0_kind != "F0_INJECTED" else "MEASURED_SEE_ROWS",
              "reference": "attn_chunked_ref (bounded, kv_chunk=1024, fp32 online softmax; no full score materialization)",
              "rows": rows}
    outp = Path(os.environ.get("QIR_F0AB_OUT", "f0ab_last.json"))
    outp.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"(report -> {outp})")


def _rerun(cand, q, k, v):
    e, m, s = _cell({"a7_v1": "a7_v1", "a7_strict": "a7_v2_strict", "a7_perf": "a7_v2_perf"}[cand])
    return fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s)


if __name__ == "__main__":
    main()
