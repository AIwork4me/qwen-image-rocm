"""H03 probes: exact query chunking, split-KV merge negative control, KV growth."""

from __future__ import annotations

import argparse
import json

import torch


def bench(fn, warmup=5, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    evs = []
    for _ in range(iters):
        s = torch.cuda.Event(True)
        e = torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        evs.append((s, e))
    torch.cuda.synchronize()
    t = sorted(s.elapsed_time(e) for s, e in evs)
    return {
        "median_ms": round(t[len(t) // 2], 3),
        "min_ms": round(t[0], 3),
        "p95_ms": round(t[int(0.95 * len(t))], 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import comfy_kitchen

    d = torch.load(a.dump, map_location="cpu", weights_only=False)
    heads = int(d["heads"])

    def to_bhnd(t):
        t = t.cuda()
        b, n, dd = t.shape
        return t.view(b, n, heads, dd // heads).transpose(1, 2)

    q, k, v = to_bhnd(d["q"]), to_bhnd(d["k"]), to_bhnd(d["v"])
    torch.cuda.synchronize()
    rec = {}
    full = comfy_kitchen.int8_attention(q, k, v)
    torch.cuda.synchronize()
    rec["full"] = bench(lambda: comfy_kitchen.int8_attention(q, k, v))
    for n in (2, 4):
        outs = []

        def run():
            outs.clear()
            step = q.shape[2] // n
            for i in range(n):
                outs.append(comfy_kitchen.int8_attention(q[:, :, i * step : (i + 1) * step], k, v))

        run()
        torch.cuda.synchronize()
        cat = torch.cat(outs, dim=2)
        rec[f"qchunk_{n}"] = {
            "bench": bench(run),
            "bitwise": bool(torch.equal(cat, full)),
            "max_abs": float((cat.float() - full.float()).abs().max()),
        }
    # split-KV naive average negative control (mathematically invalid)
    half = k.shape[2] // 2
    o1 = comfy_kitchen.int8_attention(q, k[:, :, :half], v[:, :, :half])
    o2 = comfy_kitchen.int8_attention(q, k[:, :, half:], v[:, :, half:])
    naive = (o1 + o2) * 0.5
    rec["naive_splitkv_average"] = {
        "max_abs_vs_full": float((naive.float() - full.float()).abs().max()),
        "mean_abs": float((naive.float() - full.float()).abs().mean()),
        "note": (
            "no LSE is returned by int8_attention, so a correct merge cannot be built "
            "from the public API; simple averaging is shown to be wrong"
        ),
    }
    # long-prefix KV growth
    pad = 512
    kk = torch.cat([k[:, :, :pad], k], dim=2)
    vv = torch.cat([v[:, :, :pad], v], dim=2)
    rec["kv_growth_+512"] = {
        "bench_16948": bench(lambda: comfy_kitchen.int8_attention(q, kk, vv)),
        "base_kv": int(k.shape[2]),
        "new_kv": int(k.shape[2] + pad),
    }
    json.dump(rec, open(a.out, "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
