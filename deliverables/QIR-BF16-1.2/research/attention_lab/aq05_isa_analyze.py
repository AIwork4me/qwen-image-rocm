#!/usr/bin/env python3
"""AQ05 离线 ISA 分析（.isa 重解析 + 资源矩阵汇总）。CPU-only。

用法: python3 aq05_isa_analyze.py   （模块级直接执行；无 __main__ 门）"""
import re
from pathlib import Path

ART = Path.home() / "qir/bf16_12/evidence/aq05_artifacts"
OUT = Path("/mnt/c/Users/Rocm/Desktop/Meng/repo/deliverables/QIR-BF16-1.2/reports")
SUFFIXES = ("_e32", "_e64", "_sdwa", "_dpp", "_v2", "_v3", "_v4", "_v5")


def parse_isa(p: Path):
    counts = {}
    for ln in p.read_text().splitlines():
        if not ln.startswith("\t"):
            continue
        body = ln.strip().split("//")[0].strip()
        if not body:
            continue
        m = re.match(r"^([a-z0-9_]+)", body)
        if m:
            op = m.group(1)
            counts[op] = counts.get(op, 0) + 1
    base = {}
    for op, n in counts.items():
        b = op
        for suf in SUFFIXES:
            if op.endswith(suf):
                b = op[: -len(suf)]
                break
        base[b] = base.get(b, 0) + n
    return base


def build_rows():
    rows = []
    for f in sorted(ART.glob("*.isa")):
        c = parse_isa(f)
        rows.append({
            "tag": f.stem, "total": sum(c.values()),
            "v_exp_f32": c.get("v_exp_f32", 0),
            "v_mul_f32": c.get("v_mul_f32", 0),
            "v_fma_f32": c.get("v_fma_f32", 0) + c.get("v_fmac_f32", 0),
            "v_wmma_bf16": c.get("v_wmma_f32_16x16x16_bf16", 0),
            "v_maxnum_f32": c.get("v_maxnum_f32", 0) + c.get("v_max_f32", 0),
            "v_cndmask_b32": c.get("v_cndmask_b32", 0),
            "v_cmp": sum(v for k, v in c.items() if k.startswith("v_cmp")),
            "s_barrier": c.get("s_barrier", 0),
            "s_waitcnt": c.get("s_waitcnt", 0),
            "global_load": sum(v for k, v in c.items() if k.startswith("global_load")),
            "global_store": sum(v for k, v in c.items() if k.startswith("global_store")),
            "ds_load": sum(v for k, v in c.items() if k.startswith("ds_load") or k.startswith("ds_read")),
            "ds_write": sum(v for k, v in c.items() if k.startswith("ds_write")),
            "scratch": sum(v for k, v in c.items() if "scratch" in k),
            "v_mov_b32": c.get("v_mov_b32", 0),
        })
    return rows


rows = build_rows()
hdr = list(rows[0].keys())
with open(OUT / "KERNEL_RESOURCE_MATRIX.csv", "w") as f:
    f.write(",".join(hdr) + "\n")
    for r in rows:
        f.write(",".join(str(r[k]) for k in hdr) + "\n")

cols = ["tag", "total", "v_exp_f32", "v_mul_f32", "v_fma_f32", "v_wmma_bf16",
        "v_cndmask_b32", "v_cmp", "s_waitcnt", "ds_load", "ds_write", "scratch"]
print("  ".join(f"{c[:12]:>12s}" for c in cols))
for r in rows:
    if r["tag"].startswith("fact_") or r["tag"] in ("tile_bm128_bn64_w8_s3", "tile_bm128_bn32_w8_s3"):
        print("  ".join(f"{str(r[c])[:12]:>12s}" for c in cols))
