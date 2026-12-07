"""Standalone INT8 attention benchmark on real dumped Q/K/V (QIR-1.2).

The dump is produced by the qir12_lab ComfyUI node
(QIR12_ATTN_DIR + QIR12_ATTN_DUMP_STEP/BLOCK) and contains the exact bf16
tensors the production kernel received at that block/step.

Measures (CUDA events, warmup + repeats):
  full      comfy_kitchen.int8_attention (quantize + attend, production call)
  quant     prequantize_int8_attention only
  attend    int8_attention_from_prequantized only
and compares the attention output with a chunked FP32 reference for a
sampled subset of heads (documented sampling; the candidate-vs-baseline
bitwise comparison always covers every head).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]


def sha(t):
    if t.dtype == torch.bfloat16:
        t = t.float()
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def bench(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    evs = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        evs.append((s, e))
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in evs)
    n = len(times)
    return {
        "n": n,
        "median_ms": round(times[n // 2], 4),
        "mean_ms": round(sum(times) / n, 4),
        "min_ms": round(times[0], 4),
        "p95_ms": round(times[min(n - 1, int(0.95 * n))], 4),
        "cv_pct": round(100.0 * statistics.pstdev(times) / (sum(times) / n), 3),
    }


@torch.no_grad()
def fp32_reference(q, k, v, heads, scale, ref_heads, q_chunk=1024):
    outs = []
    for h in ref_heads:
        qh = q[0, h].float()
        kh = k[0, h].float()
        vh = v[0, h].float()
        o = torch.empty(qh.shape, dtype=torch.float32, device=qh.device)
        for s in range(0, qh.shape[0], q_chunk):
            e = min(s + q_chunk, qh.shape[0])
            scores = (qh[s:e] @ kh.T) * scale
            probs = torch.softmax(scores, dim=-1)
            o[s:e] = probs @ vh
            del scores, probs
        outs.append(o)
    return outs


def compare(a, b):
    d = (a.float() - b.float()).abs()
    return {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "cosine": float(
            torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--stability-reps", type=int, default=50)
    ap.add_argument("--ref-heads", type=int, default=2)
    ap.add_argument("--baseline-out", default="")
    ap.add_argument("--save-out", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--attn-lib", default="", help="route unmasked INT8 attention to this .so")
    a = ap.parse_args()

    import comfy_kitchen
    from comfy_kitchen.backends import hip as hb

    if a.attn_lib:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "qir12_lab", str(REPO / "integrations/comfyui/qir12_lab/__init__.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod._install_attn_lib(a.attn_lib)

    d = torch.load(a.dump, map_location="cpu", weights_only=False)
    heads = int(d["heads"])

    def to_bhnd(t):
        t = t.cuda()
        if t.ndim == 3:
            b, n, d = t.shape
            t = t.view(b, n, heads, d // heads).transpose(1, 2)
        return t

    q = to_bhnd(d["q"])
    k = to_bhnd(d["k"])
    v = to_bhnd(d["v"])
    mask = d.get("mask")
    mask = mask.cuda() if mask is not None else None
    torch.cuda.synchronize()

    rec = {
        "label": a.label,
        "dump": a.dump,
        "step": d.get("step"),
        "block": d.get("block"),
        "q_shape": list(q.shape),
        "k_shape": list(k.shape),
        "v_shape": list(v.shape),
        "heads": heads,
        "dtype": str(q.dtype),
        "has_mask": mask is not None,
        "ck_version": getattr(comfy_kitchen, "__version__", "unknown"),
        "cta_k": hb._sage_cta_k(128, k.shape[2], mask is not None),
        "config": {},
    }

    out_full = comfy_kitchen.int8_attention(q, k, v, scale=None, attn_mask=mask)
    torch.cuda.synchronize()
    rec["out_shape"] = list(out_full.shape)
    rec["out_dtype"] = str(out_full.dtype)
    rec["out_sha256"] = sha(out_full)
    if a.save_out:
        torch.save({"out": out_full.detach().cpu()}, a.save_out)

    pre = comfy_kitchen.prequantize_int8_attention(q, k, v, scale=None, attn_mask=mask)
    out_pre = comfy_kitchen.int8_attention_from_prequantized(pre)
    torch.cuda.synchronize()
    rec["prequantized_out_sha256"] = sha(out_pre)
    rec["prequantized_bitwise_equal"] = bool(torch.equal(out_full, out_pre))

    rec["config"]["full"] = bench(
        lambda: comfy_kitchen.int8_attention(q, k, v, scale=None, attn_mask=mask),
        a.warmup,
        a.iters,
    )
    rec["config"]["quant"] = bench(
        lambda: comfy_kitchen.prequantize_int8_attention(q, k, v, scale=None, attn_mask=mask),
        a.warmup,
        a.iters,
    )
    rec["config"]["attend"] = bench(
        lambda: comfy_kitchen.int8_attention_from_prequantized(pre),
        a.warmup,
        a.iters,
    )

    # repeat-stability of the kernel output (race detection)
    first = out_pre.clone()
    stable = True
    for _ in range(a.stability_reps):
        o = comfy_kitchen.int8_attention_from_prequantized(pre)
        if not torch.equal(first, o):
            stable = False
            break
    rec["repeat_stable"] = stable

    # 100x throughput estimate at the production shape
    n = k.shape[2]
    qn = q.shape[2]
    flops = 2.0 * 2.0 * qn * n * 128 * heads
    ms = rec["config"]["attend"]["median_ms"]
    rec["attend_effective_tops"] = round(flops / (ms * 1e9), 3)
    rec["attend_gflop"] = round(flops / 1e9, 3)

    # sampled FP32 reference
    if a.ref_heads > 0:
        ref_heads = list(range(min(a.ref_heads, heads)))
        scale = 1.0 / (128**0.5)
        t0 = time.perf_counter()
        refs = fp32_reference(q, k, v, heads, scale, ref_heads)
        torch.cuda.synchronize()
        rec["reference_heads"] = ref_heads
        rec["reference_seconds"] = round(time.perf_counter() - t0, 2)
        rec["reference"] = []
        for i, h in enumerate(ref_heads):
            got = out_full[0, h].float()
            rec["reference"].append(
                {
                    "head": h,
                    "vs_fp32": compare(refs[i], got),
                    "kernel_out_sha256": sha(out_full[0, h]),
                }
            )

    if a.baseline_out:
        b = torch.load(a.baseline_out, map_location="cpu", weights_only=False)["out"].cuda()
        rec["vs_baseline_bitwise"] = bool(torch.equal(b, out_full))
        rec["vs_baseline_max_abs"] = float((b.float() - out_full.float()).abs().max())

    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    print(
        json.dumps(
            {
                k: rec[k]
                for k in (
                    "label",
                    "q_shape",
                    "k_shape",
                    "ck_version",
                    "cta_k",
                    "out_sha256",
                    "repeat_stable",
                    "attend_effective_tops",
                    "config",
                )
            },
            indent=1,
        )
    )
    print("ATTN_BENCH_DONE", a.out)


if __name__ == "__main__":
    main()
