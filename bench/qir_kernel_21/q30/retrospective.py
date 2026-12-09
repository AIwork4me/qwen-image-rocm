#!/usr/bin/env python3
"""Extract the usable part of the first Q30 run and quarantine the invalid part.

The first Q30 harness used the correct TN descriptors (the stock C++ call is
bitwise-equal to the Python reference) but:
  * executed the "QIR2.1 exact" arm with rocblas_gemm_algo_standard, so the
    solution_index was ignored;
  * ran the NN mode with opB=T, producing a different contraction.
Its TN-only numerical screen is retained as retrospective evidence. Its NN
timing and its "exact" baseline are not used.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

CASES = Path("/work/qir21/q30/cases")
RES = Path(__file__).resolve().parents[3] / "bench" / "results" / "qir-kernel-2.1" / "q30-hipblaslt"
OUT = Path(__file__).resolve().parents[3] / "reports" / "qir-kernel-2.1" / "q30-hipblaslt"


def main() -> int:
    rows = []
    nn_rows = []
    for p in sorted(CASES.glob("*/harness.json")):
        tag = p.parent.name
        d = json.loads(p.read_text())
        mode = d.get("mode", "tn")
        algs = d.get("algorithms", [])
        ran = [a for a in algs if a.get("ran")]
        maxabs = sorted(a["max_abs"] for a in ran if a.get("max_abs") is not None)
        rec = {
            "tag": tag,
            "mode": mode,
            "M": d.get("M"),
            "N": d.get("N"),
            "K": d.get("K"),
            "candidates": d.get("enumeration", {}).get("candidates"),
            "all_count": d.get("enumeration", {}).get("all_count"),
            "heuristic_count": d.get("enumeration", {}).get("heuristic_count"),
            "ran": len(ran),
            "exact": sum(1 for a in algs if a.get("bitwise")),
            "max_abs_min": maxabs[0] if maxabs else None,
            "max_abs_median": maxabs[len(maxabs) // 2] if maxabs else None,
            "max_abs_max": maxabs[-1] if maxabs else None,
            "workspaces": sorted({a.get("workspace_bytes") for a in algs if a.get("supported")}),
            "kernels": sorted({a.get("kernel") for a in algs if a.get("kernel")})[:3],
            "stock_cpp_bitwise_vs_ref": d.get("rocblas", {}).get("stock_bitwise"),
            "old_exact_arm_algo": "rocblas_gemm_algo_standard",
            "old_exact_arm_valid": False,
        }
        if mode == "tn":
            rows.append(rec)
        else:
            nn_rows.append(rec)

    RES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(RES / "RETROSPECTIVE_Q30_TN.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                r2 = dict(r)
                r2["workspaces"] = ";".join(str(x) for x in r2["workspaces"])
                r2["kernels"] = ";".join(r2["kernels"])
                w.writerow(r2)
    summary = {
        "source": str(CASES),
        "tn_shapes": len({(r["M"], r["N"], r["K"]) for r in rows}),
        "tn_runs": len(rows),
        "tn_exact_survivors": sum(r["exact"] for r in rows),
        "tn_candidates": sum(r["candidates"] or 0 for r in rows),
        "tn_executed_candidates": sum(r["ran"] or 0 for r in rows),
        "tn_stock_cpp_bitwise_all": all(r["stock_cpp_bitwise_vs_ref"] for r in rows),
        "tn_max_abs_range": [
            min((r["max_abs_min"] for r in rows if r["max_abs_min"] is not None), default=None),
            max((r["max_abs_max"] for r in rows if r["max_abs_max"] is not None), default=None),
        ],
        "nn_runs": len(nn_rows),
        "nn_max_abs_range": [
            min((r["max_abs_min"] for r in nn_rows if r["max_abs_min"] is not None), default=None),
            max((r["max_abs_max"] for r in nn_rows if r["max_abs_max"] is not None), default=None),
        ],
        "retained": "TN numerical screen only",
        "invalidated": [
            "old rocBLAS 'exact' timing arm (algo_standard, solution_index ignored)",
            "all NN results (opB=T; not the intended NN GEMM)",
        ],
        "note": "Not a controlled Q30 A/B. The corrected harness was not run because the GPU "
        "compute queue wedged before the first corrected measurement.",
    }
    (RES / "RETROSPECTIVE_Q30_SUMMARY.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
