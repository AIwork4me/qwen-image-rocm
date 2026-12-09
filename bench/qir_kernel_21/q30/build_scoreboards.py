#!/usr/bin/env python3
"""Build the corrected Q30 scoreboards from retained evidence only."""

from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "bench" / "results" / "qir-kernel-2.1" / "q30-hipblaslt"
REP = REPO / "reports" / "qir-kernel-2.1" / "q30-hipblaslt"


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def fnum(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def main() -> int:
    prov = read_csv(REP / "EXACT_SOLUTION_PROVENANCE_MATRIX.csv")
    retro = read_csv(RES / "RETROSPECTIVE_Q30_TN.csv")
    retro_by_shape = {}
    for r in retro:
        key = f"M{r['M']}_N{r['N']}_K{r['K']}"
        # prefer the 512MB random run; keep the max candidate count
        old = retro_by_shape.get(key)
        if old is None or int(r["candidates"]) > int(old["candidates"]):
            retro_by_shape[key] = r

    score = []
    for r in prov:
        key = f"M{r['M_tokens']}_N{r['N_out']}_K{r['K']}"
        t = retro_by_shape.get(key, {})
        score.append(
            {
                "shape_key": r["shape_key"],
                "M_tokens": r["M_tokens"],
                "N_out": r["N_out"],
                "K": r["K"],
                "role": r["role"],
                "stock_ms_historical": r["stock_microbench_ms"],
                "qir21_exact_ms_historical": r["exact_microbench_ms"],
                "qir21_solution": r["delivery_solution"],
                "qir21_exact_status": "PASS_QIR21_DELIVERY",
                "prior_hipblaslt_tn_candidates": t.get("candidates", "NOT_RUN"),
                "prior_hipblaslt_tn_ran": t.get("ran", "NOT_RUN"),
                "prior_hipblaslt_tn_exact": t.get("exact", "NOT_RUN"),
                "prior_hipblaslt_tn_max_abs_median": t.get("max_abs_median", "NOT_RUN"),
                "prior_hipblaslt_nn_status": "RETRACTED_DESCRIPTOR_BUG",
                "q30_fresh_status": "BLOCKED_GPU_QUEUE_WEDGE",
                "winner": "QIR21_TENSILE_EXACT",
                "exact_gate": "QIR21_EXACT_PASS;NO_Q30_CANDIDATE_ADMITTED",
                "note": "stock/exact columns are QIR2.0/QIR2.1 historical receipts, "
                "not a Q30 A/B; prior TN screen is retrospective and did not test "
                "rocBLAS solution-index requalification",
            }
        )
    # extended 16384-token shapes (separate denominator)
    for n, k, role in (
        (4096, 4096, "extended 2048-class attention/out"),
        (24576, 4096, "extended 2048-class MLP gate/up"),
        (4096, 12288, "extended 2048-class MLP down"),
    ):
        t = retro_by_shape.get(f"M16384_N{n}_K{k}", {})
        score.append(
            {
                "shape_key": f"16384x{n}x{k}",
                "M_tokens": 16384,
                "N_out": n,
                "K": k,
                "role": role,
                "stock_ms_historical": "NOT_QUALIFIED",
                "qir21_exact_ms_historical": "NOT_QUALIFIED_QIR21_16384_FALLBACK",
                "qir21_solution": "NO_QUALIFIED_16384_SOLUTION",
                "qir21_exact_status": "QIR21_DECLARED_FALLBACK",
                "prior_hipblaslt_tn_candidates": t.get("candidates", "NOT_RUN"),
                "prior_hipblaslt_tn_ran": t.get("ran", "NOT_RUN"),
                "prior_hipblaslt_tn_exact": t.get("exact", "NOT_RUN"),
                "prior_hipblaslt_tn_max_abs_median": t.get("max_abs_median", "NOT_RUN"),
                "prior_hipblaslt_nn_status": "RETRACTED_DESCRIPTOR_BUG",
                "q30_fresh_status": "BLOCKED_GPU_QUEUE_WEDGE",
                "winner": "QIR21_FALLBACK",
                "exact_gate": "NOT_QUALIFIED_EXTENDED_SHAPE",
                "note": "extended shape; excluded from the 15-shape denominator",
            }
        )
    with open(REP / "CROSS_LIBRARY_GEMM_SCOREBOARD.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(score[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(score)

    coverage = []
    for r in prov:
        key = f"M{r['M_tokens']}_N{r['N_out']}_K{r['K']}"
        t = retro_by_shape.get(key, {})
        coverage.append(
            {
                "shape_key": r["shape_key"],
                "qir20_enumeration_present": r["qir20_enumeration_present"],
                "qir20_candidates": r["qir20_candidates"],
                "qir20_exact_survivors": r["qir20_exact_survivors"],
                "qir20_fastest_exact": r["qir20_fastest_exact_solution"],
                "qir20_fastest_exact_ms": r["qir20_fastest_exact_ms"],
                "delivered_solution": r["delivery_solution"],
                "provenance_status": r["provenance_status"],
                "q30_prior_tn_candidates": t.get("candidates", "NOT_RUN"),
                "q30_prior_tn_ran": t.get("ran", "NOT_RUN"),
                "q30_prior_tn_exact": t.get("exact", "NOT_RUN"),
                "q30_corrected_fresh_enumeration": "NOT_RUN_GPU_WEDGE",
            }
        )
    with open(REP / "ALGORITHM_SEARCH_COVERAGE.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(coverage[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(coverage)

    # full DiT scoreboard: no Q30 arm was run
    dit = []
    for res, steps in (
        ("1024x1024", 24),
        ("1024x1024", 40),
        ("2048x2048", 24),
        ("1536x2048", 24),
        ("1920x1088", 40),
        ("2048x1536", 40),
        ("2752x1536", 24),
    ):
        dit.append(
            {
                "resolution": res,
                "steps": steps,
                "qir21_reference": "AVAILABLE_IN_QIR21_EVIDENCE",
                "q30_candidate": "NOT_RUN_GPU_QUEUE_WEDGE",
                "incremental_reduction_pct": "NOT_ESTABLISHED",
                "quality": "NOT_RUN",
                "note": "no Q30 candidate passed the EXACT microbench gate",
            }
        )
    with open(REP / "LT_FULL_DIT_PERFORMANCE_SCOREBOARD.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dit[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(dit)

    workspace = [
        {
            "candidate": "QIR21_TENSILE_EXACT",
            "workspace": "INTERNAL_NOT_REPORTED_PER_SOLUTION",
            "max_workspace_bytes": "NOT_ESTABLISHED",
            "exact": "PASS",
            "status": "UNCHANGED",
        },
        {
            "candidate": "DIRECT_HIPBLASLT_TN",
            "workspace": "0 for most supported; up to 136,323,072 bytes observed",
            "max_workspace_bytes": 136323072,
            "exact": "0 survivors (prior retrospective)",
            "status": "NOT_ADMITTED",
        },
        {
            "candidate": "DIRECT_HIPBLASLT_NN",
            "workspace": "NOT_MEASURED",
            "max_workspace_bytes": "NOT_ESTABLISHED",
            "exact": "RETRACTED",
            "status": "INVALID_EVIDENCE",
        },
        {
            "candidate": "BF16_FUSED_QKV",
            "workspace": "NOT_MEASURED",
            "max_workspace_bytes": "NOT_ESTABLISHED",
            "exact": "CPU_ALGEBRA_ONLY",
            "status": "GPU_BLOCKED",
        },
    ]
    with open(REP / "LT_WORKSPACE_PARETO.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(workspace[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(workspace)

    print("wrote scoreboards", len(score), len(coverage), len(dit), len(workspace))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
