"""H01 attention trace analysis: shape inventory, per-step totals, roofline.

Reads the attention.jsonl files produced by integrations/comfyui/qir12_lab
(QIR12_ATTN_DIR) and writes:
  ATTENTION_SHAPE_INVENTORY.csv
  ATTENTION_STEP_TOTALS.csv
  attention_roofline.json

Roofline assumptions: HD=128, heads from the trace; q/k shapes are the 3D
(B, N, H*D) tensors handed to the attention backend. FLOPs = 2 (QK) + 2 (PV)
per multiply-add pair, i.e. 4 * Nq * Nk * HD * H. Masked prefix passes are
included in the totals with their real (tiny) shapes.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def load(dirpath):
    rows = []
    p = Path(dirpath) / "attention.jsonl"
    if not p.exists():
        return rows
    for line in p.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def summarize(rows, label):
    per_step = defaultdict(
        lambda: {
            "ms": 0.0,
            "calls": 0,
            "int8_ms": 0.0,
            "int8_calls": 0,
            "flash_ms": 0.0,
            "flash_calls": 0,
            "prefix_ms": 0.0,
            "prefix_calls": 0,
            "target_ms": 0.0,
            "target_calls": 0,
        }
    )
    shapes = defaultdict(lambda: {"calls": 0, "ms": 0.0})
    for r in rows:
        st = r["step"]
        ms = r["attn_gpu_ms"]
        q = r["q_shape"] or []
        k = r["k_shape"] or []
        nq = q[1] if len(q) > 1 else 0
        nk = k[1] if len(k) > 1 else 0
        is_prefix = nq < 512
        is_int8 = r.get("preferred") == "comfy_kitchen_int8"
        d = per_step[st]
        d["ms"] += ms
        d["calls"] += 1
        if is_int8:
            d["int8_ms"] += ms
            d["int8_calls"] += 1
        else:
            d["flash_ms"] += ms
            d["flash_calls"] += 1
        if is_prefix:
            d["prefix_ms"] += ms
            d["prefix_calls"] += 1
        else:
            d["target_ms"] += ms
            d["target_calls"] += 1
        key = (tuple(q), tuple(k), r.get("preferred"), bool(r.get("mask")))
        shapes[key]["calls"] += 1
        shapes[key]["ms"] += ms
    out = []
    for st in sorted(per_step):
        d = dict(per_step[st])
        for k_ in ("ms", "int8_ms", "flash_ms", "prefix_ms", "target_ms"):
            d[k_] = round(d[k_], 3)
        out.append({"resolution": label, "step": st, **d})
    shape_rows = []
    for (q, k, pref, mask), v in sorted(shapes.items(), key=lambda x: -x[1]["ms"]):
        nq = q[1] if len(q) > 1 else 0
        nk = k[1] if len(k) > 1 else 0
        heads = 32
        flops = 4.0 * nq * nk * 128 * heads
        shape_rows.append(
            {
                "resolution": label,
                "q_shape": "x".join(map(str, q)),
                "k_shape": "x".join(map(str, k)),
                "backend": pref or "default_flash",
                "mask": int(mask),
                "calls": v["calls"],
                "total_ms": round(v["ms"], 3),
                "per_call_ms": round(v["ms"] / max(1, v["calls"]), 3),
                "q_len": nq,
                "kv_len": nk,
                "gflop_per_call": round(flops / 1e9, 3),
                "effective_tops": round(flops * v["calls"] / (v["ms"] * 1e9), 2)
                if v["ms"]
                else None,
            }
        )
    total_ms = sum(r["attn_gpu_ms"] for r in rows)
    first = out[0] if out else None
    cached = [o for o in out if o["step"] >= 1]
    rec = {
        "resolution": label,
        "attention_calls": len(rows),
        "steps": len(out),
        "total_attention_ms_all_steps": round(total_ms, 2),
        "first_step": first,
        "cached_step_median_ms": round(sorted(o["ms"] for o in cached)[len(cached) // 2], 2)
        if cached
        else None,
        "cached_step_min_ms": round(min(o["ms"] for o in cached), 2) if cached else None,
        "cached_step_max_ms": round(max(o["ms"] for o in cached), 2) if cached else None,
    }
    return out, shape_rows, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--step-ms", default="", help="label:cachedstep_ms for share")
    ap.add_argument("trace", nargs="+", help="label=dir")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    step_share = {}
    for spec in [x for x in a.step_ms.split(",") if x]:
        k, _, v = spec.partition(":")
        step_share[k] = float(v)
    all_steps, all_shapes, recs = [], [], []
    for spec in a.trace:
        label, _, d = spec.partition("=")
        rows = load(d)
        if not rows:
            print("WARN no rows", spec)
            continue
        steps, shapes, rec = summarize(rows, label)
        all_steps += steps
        all_shapes += shapes
        if label in step_share:
            c = rec["cached_step_median_ms"]
            rec["cached_step_reference_ms"] = step_share[label]
            rec["attention_share_pct"] = round(100.0 * c / step_share[label], 2)
        recs.append(rec)
        print(json.dumps(rec, indent=1))
    with open(out / "ATTENTION_STEP_TOTALS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_steps[0].keys()))
        w.writeheader()
        w.writerows(all_steps)
    with open(out / "ATTENTION_SHAPE_INVENTORY.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_shapes[0].keys()))
        w.writeheader()
        w.writerows(all_shapes)
    (out / "attention_roofline.json").write_text(json.dumps(recs, indent=1))
    print("H01_ANALYZE_DONE", out)


if __name__ == "__main__":
    main()
