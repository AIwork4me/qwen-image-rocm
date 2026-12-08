#!/usr/bin/env python3
"""Turn torch-profiler key_averages into QIR-2.0 operator/kernel scoreboards.

This is attribution evidence (profiler overhead is high), not a performance
scoreboard.  Kernel names are the real ROCm kernel symbols reported by the
profiler; fields that this trace cannot provide are emitted as null with
UNAVAILABLE.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def is_device_kernel(key: str) -> bool:
    if key.startswith(
        (
            "aten::",
            "PythonSubclass",
            "comfy_kitchen::",
            "hipLaunchKernel",
            "cudaLaunchKernel",
            "Memcpy",
            "Memset",
        )
    ):
        return False
    return True


def gemm_role(key: str, shapes: str) -> str | None:
    if not key.startswith("aten::mm"):
        return None
    if "24576" in shapes and "4096, 4096" in shapes:
        return "mlp_gate_up"
    if "12288" in shapes:
        return "mlp_down"
    if "4096, 4096" in shapes:
        return "qkv_or_attention_out"
    return "gemm_other"


def category(key: str) -> str:
    k = key.lower()
    if "flash_attention" in k or "attn" in k or "attention" in k:
        return "attention"
    if k.startswith("aten::mm") or "gemm" in k or "cijk_" in k or "tensile" in k:
        return "gemm"
    if "adaln" in k or "modulation" in k:
        return "modulation"
    if "rms_rope" in k or "rmsnorm" in k or "rope" in k:
        return "norm_rope"
    if "conv" in k:
        return "conv"
    if "cat" in k or "copy" in k or "contiguous" in k or "clone" in k:
        return "copy"
    if "elementwise" in k or k.startswith("aten::mul") or k.startswith("aten::add"):
        return "elementwise"
    if "launch" in k:
        return "launch"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("profiles", nargs="+", help="NAME=key_averages.json")
    ap.add_argument("--csv", default="evidence/OPERATOR_LATENCY.csv")
    a = ap.parse_args()
    rows = []
    cat_totals: dict[str, dict[str, float]] = {}
    for spec in a.profiles:
        name, path = spec.split("=", 1)
        data = json.loads(Path(path).read_text())
        for r in data["key_averages"]:
            cat = category(r["key"])
            counted = is_device_kernel(r["key"])
            rows.append(
                {
                    "arm": name,
                    "call_index": data.get("call_index"),
                    "category": cat,
                    "operator": r["key"][:200],
                    "count": r["count"],
                    "self_cuda_ms": r["self_cuda_ms"],
                    "cuda_ms": r["cuda_ms"],
                    "self_cpu_ms": r["self_cpu_ms"],
                    "input_shapes": (r.get("input_shapes") or "")[:400],
                    "kernel_name": r["key"]
                    if cat in ("gemm", "attention", "modulation", "norm_rope", "conv")
                    else None,
                    "grid": None,
                    "block": None,
                    "vgpr": None,
                    "sgpr": None,
                    "lds_bytes": None,
                    "occupancy": None,
                    "gemm_role": gemm_role(r["key"], r.get("input_shapes") or ""),
                    "counted_in_total": counted,
                    "measurement_status": (
                        "TORCH_PROFILER_KEY_AVERAGES; grid/block/occupancy "
                        "UNAVAILABLE in this trace"
                    ),
                }
            )
            if counted:
                cat_totals.setdefault(name, {})
                cat_totals[name][cat] = cat_totals[name].get(cat, 0.0) + r["self_cuda_ms"]
    out = Path(a.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    for name, cats in cat_totals.items():
        total = sum(cats.values())
        print(f"[{name}] total_self_cuda_ms={total:.2f}")
        for cat, ms in sorted(cats.items(), key=lambda kv: -kv[1]):
            print(f"  {cat:12s} {ms:9.2f} ms  {100 * ms / total:6.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
