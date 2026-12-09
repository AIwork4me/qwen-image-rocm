#!/usr/bin/env python3
"""Q30 LT01/LT02/LT03 cross-library quality-constrained competition."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

if os.environ.get("Q30_ALLOW_LEGACY_INVALID") != "1":
    sys.exit(
        "LEGACY_INVALID: run_cross_library.py drives the first Q30 harness "
        "(algo_standard and opB=T). Use cross_library.cpp with --preflight. "
        "Set Q30_ALLOW_LEGACY_INVALID=1 only for historical reproduction."
    )

REPO = Path(__file__).resolve().parents[3]
PKG = REPO / "delivery" / "qir-kernel-2.1"
HARNESS = REPO / "bench" / "qir_kernel_21" / "q30" / "hipblaslt_exact"
PREP = REPO / "bench" / "qir_kernel_21" / "q30" / "prep_case.py"
PY = "/opt/work/venv/bin/python"
CAPTURE = Path("/work/qir21/capture/full")
OUT = REPO / "bench" / "results" / "qir-kernel-2.1" / "q30-hipblaslt"
CASES = Path("/work/qir21/q30/cases")

ROLE_TO_KEY = {
    "qkv": "transformer_blocks.0.attn.to_q.weight",
    "out": "transformer_blocks.0.attn.to_out.0.weight",
    "gate": "transformer_blocks.0.img_mlp.gate_up.weight",
    "down": "transformer_blocks.0.img_mlp.out.weight",
}


def weight_key(role: str) -> str:
    if "gate" in role:
        return ROLE_TO_KEY["gate"]
    if "down" in role:
        return ROLE_TO_KEY["down"]
    if "qkv" in role:
        return ROLE_TO_KEY["qkv"]
    return ROLE_TO_KEY["out"]


def table_rows():
    import sys as _sys

    _sys.path.insert(0, str(PKG))
    from src.solution_table import parse_table

    t = parse_table(PKG / "configs" / "gemm_exact_w7900_linux.csv")
    out = []
    for r in t.rows:
        out.append(
            {
                "M": r.n,
                "N": r.m,
                "K": r.k,
                "solution": r.solution,
                "solution_id": int(r.solution.rsplit("_", 1)[1]),
                "shape": r.shape_key,
            }
        )
    return out


def prep_and_run(shape, mode, workspace_mb, max_algos, activation, seed=20261208):
    M, N, K = shape["M"], shape["N"], shape["K"]
    tag = f"M{M}_N{N}_K{K}_{mode}_ws{workspace_mb}_{'real' if activation else 'rand'}"
    case = CASES / tag
    if not (case / "meta.json").exists():
        cmd = [
            PY,
            str(PREP),
            "--M",
            str(M),
            "--N",
            str(N),
            "--K",
            str(K),
            "--weight-key",
            shape["weight_key"],
            "--layout",
            mode,
            "--out",
            str(case),
            "--seed",
            str(seed),
        ]
        if activation:
            cmd += ["--activation", str(activation)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    out = case / "harness.json"
    sol = shape["solution_id"] if mode == "tn" else 0
    cmd = [
        str(HARNESS),
        "--mode",
        mode,
        "--a",
        str(case / "a.bin"),
        "--b",
        str(case / "b.bin"),
        "--ref",
        str(case / "ref.bin"),
        "--out",
        str(out),
        "--M",
        str(M),
        "--N",
        str(N),
        "--K",
        str(K),
        "--max-algos",
        str(max_algos),
        "--workspace-mb",
        str(workspace_mb),
        "--rocblas-solution",
        str(sol),
        "--warmup",
        "5",
        "--iters",
        "20",
    ]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    if cp.returncode != 0:
        return {"error": cp.stderr[-2000:] or cp.stdout[-2000:], "shape": shape, "mode": mode}
    data = json.loads(out.read_text())
    meta = json.loads((case / "meta.json").read_text())
    algs = [a for a in data["algorithms"] if a["bitwise"] and a["ran"] and a["repeat_equal"]]
    timed = [a for a in algs if a["median_ms"] > 0]
    best = (
        min(timed, key=lambda a: a["median_ms"])
        if timed
        else (min(algs, key=lambda a: a["short_ms"]) if algs else None)
    )
    roc = data["rocblas"]
    rec = {
        "shape": f"M{M}_N{N}_K{K}",
        "M": M,
        "N": N,
        "K": K,
        "mode": mode,
        "workspace_budget_mb": workspace_mb,
        "activation": meta["activation"],
        "ref_sha256": meta["ref_sha256"],
        "enumeration": data["enumeration"],
        "rocblas_exact_solution": roc["exact_solution"],
        "rocblas_stock_ms": roc["stock_median_ms"],
        "rocblas_stock_bitwise": roc["stock_bitwise"],
        "rocblas_exact_ms": roc["exact_median_ms"],
        "rocblas_exact_bitwise": roc["exact_bitwise"],
        "hipblaslt_candidates": len(data["algorithms"]),
        "hipblaslt_ran": sum(1 for a in data["algorithms"] if a["ran"]),
        "hipblaslt_exact": len(algs),
        "best_hipblaslt": best,
    }
    if best and rec["rocblas_exact_ms"] and roc["exact_bitwise"]:
        rec["improvement_vs_qir21_pct"] = round(
            100 * (rec["rocblas_exact_ms"] - best["median_ms"]) / rec["rocblas_exact_ms"], 3
        )
    if best and rec["rocblas_stock_ms"] and roc["stock_bitwise"]:
        rec["improvement_vs_stock_pct"] = round(
            100 * (rec["rocblas_stock_ms"] - best["median_ms"]) / rec["rocblas_stock_ms"], 3
        )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="all")
    ap.add_argument("--modes", default="tn,nn")
    ap.add_argument("--workspace-mb", type=int, default=512)
    ap.add_argument("--max-algos", type=int, default=128)
    ap.add_argument("--real-activation", action="store_true")
    ap.add_argument("--workspace-matrix", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = table_rows()
    if args.shapes != "all":
        wanted = set(args.shapes.split(","))
        rows = [
            r for r in rows if r["shape"] in wanted or f"M{r['M']}_N{r['N']}_K{r['K']}" in wanted
        ]
    # role map from qualified_shapes.json
    qs = json.loads((PKG / "configs" / "qualified_shapes.json").read_text())["shapes"]
    for r in rows:
        r["weight_key"] = weight_key(qs[r["shape"]]["role"])
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    records = []
    raw_path = out / "CROSS_LIBRARY_RAW_TIMINGS.jsonl"
    raw_lines = []
    if raw_path.exists():
        raw_lines = [x for x in raw_path.read_text().splitlines() if x]
    for r in rows:
        for mode in modes:
            print(f"[q30] {r['shape']} {mode} ws={args.workspace_mb}", flush=True)
            rec = prep_and_run(r, mode, args.workspace_mb, args.max_algos, None)
            records.append(rec)
            raw_lines.append(json.dumps(rec, sort_keys=True))
            raw_path.write_text("\n".join(raw_lines) + "\n")
            if "error" in rec:
                print("[q30] ERROR", r["shape"], mode, rec["error"][:300])
            else:
                print(
                    f"[q30] exact={rec['hipblaslt_exact']} best="
                    f"{rec['best_hipblaslt']['median_ms'] if rec['best_hipblaslt'] else None}ms "
                    f"roc={rec['rocblas_exact_ms']}ms impr={rec.get('improvement_vs_qir21_pct')}%"
                )
            if args.real_activation and r["M"] == 4096:
                cap = CAPTURE / f"{r['M']}x{r['N']}x{r['K']}.pt"
                if cap.exists():
                    rec2 = prep_and_run(r, mode, args.workspace_mb, args.max_algos, cap, seed=0)
                    if "error" in rec2:
                        rec2["shape_tag"] = "error_real"
                    else:
                        rec2["shape_tag"] = str(rec2.get("shape", "")) + "_real"
                    records.append(rec2)
                    raw_lines.append(json.dumps(rec2, sort_keys=True))
                    raw_path.write_text("\n".join(raw_lines) + "\n")
    if args.workspace_matrix:
        rep = {
            "M": 4096,
            "N": 24576,
            "K": 4096,
            "weight_key": ROLE_TO_KEY["gate"],
            "solution_id": None,
        }
        # fetch solution id
        for r in rows:
            if r["M"] == 4096 and r["N"] == 24576 and r["K"] == 4096:
                rep = r
        for ws in (0, 32, 128, 256, 512):
            rec = prep_and_run(rep, "tn", ws, args.max_algos, None)
            records.append(rec)
            raw_lines.append(json.dumps(rec, sort_keys=True))
    raw_path.write_text("\n".join(raw_lines) + ("\n" if raw_lines else ""))
    scoreboard = []
    for rec in records:
        best = rec.get("best_hipblaslt") or {}
        scoreboard.append(
            {
                "shape": rec.get("shape"),
                "mode": rec.get("mode"),
                "activation": rec.get("activation"),
                "workspace_budget_mb": rec.get("workspace_budget_mb"),
                "candidates": rec.get("hipblaslt_candidates"),
                "ran": rec.get("hipblaslt_ran"),
                "exact_survivors": rec.get("hipblaslt_exact"),
                "rocblas_stock_ms": rec.get("rocblas_stock_ms"),
                "rocblas_exact_ms": rec.get("rocblas_exact_ms"),
                "best_hipblaslt_ms": best.get("median_ms"),
                "best_kernel": best.get("kernel"),
                "best_solution": best.get("solution"),
                "best_algo_index": best.get("algo_index"),
                "best_workspace_bytes": best.get("workspace_bytes"),
                "improvement_vs_qir21_pct": rec.get("improvement_vs_qir21_pct"),
                "improvement_vs_stock_pct": rec.get("improvement_vs_stock_pct"),
                "rocblas_exact_bitwise": rec.get("rocblas_exact_bitwise"),
            }
        )
    with open(out / "CROSS_LIBRARY_GEMM_SCOREBOARD.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scoreboard[0]))
        w.writeheader()
        w.writerows(scoreboard)
    print("Q30_MATRIX_DONE", len(scoreboard))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
