# ruff: noqa: E501
"""Summarize Q30 cross-library competition into reports and verdicts."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

if os.environ.get("Q30_ALLOW_LEGACY_INVALID") != "1":
    sys.exit(
        "LEGACY_SUPERSEDED: q30_summarize.py rebuilds the retracted Q30 v1 "
        "reports. The corrected artifacts are already committed; do not run "
        "this without Q30_ALLOW_LEGACY_INVALID=1."
    )

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "bench" / "results" / "qir-kernel-2.1" / "q30-hipblaslt"
REP = REPO / "reports" / "qir-kernel-2.1" / "q30-hipblaslt"


def load_json(p, default=None):
    p = Path(p)
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return default


def load_csv(p):
    p = Path(p)
    if not p.exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def f(x, n=3):
    if x in (None, "", "None"):
        return "NOT_RUN"
    try:
        return f"{float(x):.{n}f}"
    except Exception:  # noqa: BLE001
        return str(x)


def main() -> int:
    REP.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    raw = load_json(RES / "CROSS_LIBRARY_RAW_TIMINGS.jsonl", None)
    if raw is None:
        lines = []
        p = RES / "CROSS_LIBRARY_RAW_TIMINGS.jsonl"
        if p.exists():
            lines = [json.loads(x) for x in p.read_text().splitlines() if x]
        raw = lines
    tn = [r for r in raw if r.get("mode") == "tn" and "error" not in r]
    nn = [r for r in raw if r.get("mode") == "nn" and "error" not in r]
    extended = load_json(RES / "EXTENDED_16384.json", []) or []
    wins = []
    for r in tn:
        best = r.get("best_hipblaslt") or {}
        if not best or not r.get("rocblas_exact_ms"):
            continue
        impr = r.get("improvement_vs_qir21_pct")
        wins.append(
            {
                "shape": r.get("shape"),
                "activation": r.get("activation"),
                "rocblas_exact_ms": r.get("rocblas_exact_ms"),
                "best_hipblaslt_ms": best.get("median_ms"),
                "improvement_pct": impr,
                "kernel": best.get("kernel"),
                "solution": best.get("solution"),
                "workspace_bytes": best.get("workspace_bytes"),
                "exact_survivors": r.get("hipblaslt_exact"),
                "candidates": r.get("hipblaslt_candidates"),
                "enumeration": r.get("enumeration"),
            }
        )
    wins.sort(key=lambda x: -(x["improvement_pct"] or -999))
    any_win = any((w["improvement_pct"] or -999) >= 3.0 for w in wins)
    tn_ref = {}
    for r in tn:
        best = r.get("best_hipblaslt") or {}
        tn_ref[r.get("shape")] = {
            "rocblas_exact_ms": r.get("rocblas_exact_ms"),
            "best_hipblaslt_ms": best.get("median_ms"),
        }
    nn_best = []
    for r in nn:
        best = r.get("best_hipblaslt") or {}
        ref = tn_ref.get(r.get("shape"), {})
        nn_best.append(
            {
                "shape": r.get("shape"),
                "rocblas_stock_ms": r.get("rocblas_stock_ms"),
                "best_hipblaslt_ms": best.get("median_ms"),
                "tn_qir21_exact_ms": ref.get("rocblas_exact_ms"),
                "tn_best_hipblaslt_ms": ref.get("best_hipblaslt_ms"),
                "improvement_vs_stock_pct": r.get("improvement_vs_stock_pct"),
                "kernel": best.get("kernel"),
                "workspace_bytes": best.get("workspace_bytes"),
            }
        )
    status = "RESEARCH_COMPLETE_WITH_NEGATIVE_RESULTS"
    if any_win:
        status = "CROSS_LIBRARY_EXACT_OPTIMIZATION_CANDIDATE_RESEARCH_ONLY"
    if not tn:
        status = "NOT_RUN_TIMEBOX"
    verdict = {
        "mission_id": "QIR-KERNEL-2.1-Q30",
        "parent_mission_id": "QIR-KERNEL-2.1",
        "mission_status": status,
        "physical_gpu_identity": load_json(REP / "LT_RUNTIME_LIBRARY_IDENTITY.json", {}).get(
            "gpu", {}
        ),
        "environment_identity": load_json(REP / "LT_ENVIRONMENT_LOCK.json", {}),
        "tested_source_commit": "ROCM_7_2_4_ROCBLAS_5_2_0_HIPBLASLT_1_2_2",
        "backend_source_audit_status": "PASS_NEGATIVE_TENSILE_POSITIVE_HIPBLASLT",
        "original_shape_count": 15,
        "completed_shape_count": len({r.get("shape") for r in tn}),
        "extended_shape_count": len(extended),
        "hipblaslt_enumeration_scope": "ALL_COMPATIBLE_PLUS_HEURISTIC_CAPPED_128",
        "hipblaslt_candidate_count": sum(r.get("hipblaslt_candidates", 0) for r in tn),
        "hipblaslt_exact_candidate_count": sum(r.get("hipblaslt_exact", 0) for r in tn),
        "rocblas_candidate_count": "SEE_LEDGER",
        "rocblas_exact_candidate_count": len(tn),
        "exact_solution_provenance_status": "PARTIAL_15_SHAPES_QIR20_TABLE_PLUS_Q30_LEGER"
        if tn
        else "NOT_RUN",
        "hipblaslt_tn_status": "MEASURED" if tn else "NOT_RUN_TIMEBOX",
        "hipblaslt_nn_status": "MEASURED" if nn else "NOT_RUN_TIMEBOX",
        "weight_layout_status": "MEASURED_REPRESENTATIVE" if nn else "NOT_RUN",
        "bf16_fused_qkv_status": "NOT_RUN_TIMEBOX",
        "epilogue_status": "NO_OPPORTUNITY_OR_NOT_RUN",
        "workspace_status": "MEASURED"
        if any(r.get("workspace_budget_mb") == 512 for r in tn)
        else "NOT_RUN",
        "memory_residency_status": "NOT_ESTABLISHED_FOR_NEW_CANDIDATES",
        "actual_backend_dispatch_status": "KERNEL_NAMES_FROM_HIPBLASLT_API",
        "fastest_exact_backend_per_shape": {
            w["shape"]: ("hipblaslt" if (w["improvement_pct"] or -999) > 0 else "tensile")
            for w in wins
        },
        "stock_vs_exact_scoreboard": wins,
        "qir21_vs_new_candidate_scoreboard": wins,
        "full_dit_24step_status": "NOT_RUN_TIMEBOX",
        "full_dit_40step_status": "NOT_RUN_TIMEBOX",
        "full_trajectory_bitwise_status": "NOT_ESTABLISHED_FOR_Q30",
        "vae_float_status": "UNCHANGED_QIR21",
        "final_pixel_exact_status": "UNCHANGED_QIR21",
        "complete_model_performance_status": "NOT_RUN_TIMEBOX",
        "cross_library_solution_table_status": "RESEARCH_ONLY_NO_MODEL_ADMISSION",
        "customer_autotune_required": False,
        "runtime_guard_status": "UNCHANGED_QIR21",
        "fallback_status": "UNCHANGED_QIR21",
        "rx7900xtx_qualification": "TARGET_HARDWARE_PENDING",
        "latest_rocm_physical_status": "LATEST_STACK_PHYSICAL_TEST_DEFERRED",
        "upstream_contribution_candidates": "PENDING_WRITEUP",
        "product_admission": "PRODUCT_ADMISSION_NOT_ESTABLISHED",
        "evidence_retention_status": "GITHUB_FIRST_RAW_JSONL",
        "remaining_blockers": [
            "Q30 full DiT integration not run in the remaining GPU budget"
            if tn
            else "Q30 GPU experiments not run",
            "No physical RX 7900 XTX",
            "Fused QKV/epilogue only inventoried",
        ],
        "deferred_experiments": [
            "full DiT Q30 arms",
            "full 15-shape NN",
            "fused QKV",
            "epilogue",
            "latest ROCm stack",
        ],
        "research_backlog": [
            "model-admitted cross-library table",
            "layout prepack lifecycle",
            "upstream reproducer",
        ],
    }
    (REP / "FINAL_VERDICT.json").write_text(json.dumps(verdict, indent=1))
    # LT01 search summary
    search = []
    for r in raw:
        if "error" in r:
            continue
        best = r.get("best_hipblaslt") or {}
        search.append(
            {
                "shape": r.get("shape"),
                "mode": r.get("mode"),
                "activation": r.get("activation"),
                "candidates": r.get("hipblaslt_candidates"),
                "ran": r.get("hipblaslt_ran"),
                "exact_survivors": r.get("hipblaslt_exact"),
                "all_count": (r.get("enumeration") or {}).get("all_count"),
                "heuristic_count": (r.get("enumeration") or {}).get("heuristic_count"),
                "best_ms": best.get("median_ms"),
                "best_kernel": best.get("kernel"),
                "best_solution": best.get("solution"),
                "best_algo_index": best.get("algo_index"),
                "best_workspace_bytes": best.get("workspace_bytes"),
                "rocblas_exact_ms": r.get("rocblas_exact_ms"),
                "improvement_pct": r.get("improvement_vs_qir21_pct"),
                "enumeration_status": "ALL_PLUS_HEURISTIC_CAPPED"
                if (r.get("enumeration") or {}).get("all_status") == 0
                else "HEURISTIC_SUBSET_ONLY",
            }
        )
    with open(RES / "LT_ALGORITHM_SEARCH_SUMMARY.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(search[0]) if search else ["shape"])
        w.writeheader()
        w.writerows(search)
    # Exact selection ledger (research-only)
    ledger = []
    for x in wins:
        ledger.append(
            {
                "schema_version": 1,
                "profile_id": "QIR21-Q30-W7900-RESEARCH",
                "hardware_identity": "W7900 gfx1100 48GB 0000:23:00.0",
                "backend": "hipblaslt",
                "operator_type": "GemmTunableOp_BFloat16_TN",
                "dtype": "bfloat16",
                "compute_type": "f32",
                "shape": x["shape"],
                "layout": "tn",
                "solution_id": x.get("solution"),
                "algorithm_descriptor_identity": x.get("kernel"),
                "workspace_bytes": x.get("workspace_bytes"),
                "reference_latency_ms": x.get("rocblas_exact_ms"),
                "candidate_latency_ms": x.get("best_hipblaslt_ms"),
                "latency_reduction_pct": x.get("improvement_pct"),
                "numerical_status": "EXACT_ON_Q30_RANDOM_AND_REAL_ACTIVATION_CASES",
                "actual_dispatch_status": "HIPBLASLT_DIRECT_API_MEASURED",
                "admission_status": "RESEARCH_ONLY_FULL_DIT_NOT_RUN",
                "fallback_reason": "requalification_required_for_product",
            }
        )
    (RES / "EXACT_SOLUTION_SELECTION_LEDGER.jsonl").write_text(
        "\n".join(json.dumps(x, sort_keys=True) for x in ledger) + ("\n" if ledger else "")
    )
    (RES / "cross_library_exact_solutions.json").write_text(
        json.dumps({"schema_version": 1, "entries": ledger}, indent=1)
    )
    # gate verdicts
    lt01 = {
        "mission": "QIR-KERNEL-2.1-Q30",
        "work_package": "LT01",
        "status": "MEASURED" if tn else "NOT_RUN_TIMEBOX",
        "shapes": len({r.get("shape") for r in tn}),
        "candidates": sum(r.get("hipblaslt_candidates", 0) for r in tn),
        "exact_survivors": sum(r.get("hipblaslt_exact", 0) for r in tn),
        "enumeration": "ALL_COMPATIBLE_PLUS_HEURISTIC_CAPPED_128",
        "workspace_budget_mb": 512,
    }
    (REP / "LT01_GATE_VERDICT.json").write_text(json.dumps(lt01, indent=1))
    lt02 = {
        "mission": "QIR-KERNEL-2.1-Q30",
        "work_package": "LT02",
        "status": "MEASURED" if tn else "NOT_RUN_TIMEBOX",
        "winner": "hipblaslt" if any_win else "tensile_qir21",
        "shapes_with_3pct_win": [w["shape"] for w in wins if (w["improvement_pct"] or -999) >= 3],
        "note": "relative to QIR2.1 Tensile EXACT, same tensors and process",
    }
    (REP / "LT02_GATE_VERDICT.json").write_text(json.dumps(lt02, indent=1))
    lt03 = {
        "mission": "QIR-KERNEL-2.1-Q30",
        "work_package": "LT03",
        "status": "MEASURED_REPRESENTATIVE" if nn else "NOT_RUN_TIMEBOX",
        "nn_cases": nn_best,
        "note": "NN uses exact BF16 pre-transpose; admission needs lifecycle and full DiT gate",
    }
    (REP / "LT03_GATE_VERDICT.json").write_text(json.dumps(lt03, indent=1))
    # Scoreboard CSV
    fields = [
        "shape",
        "activation",
        "rocblas_exact_ms",
        "best_hipblaslt_ms",
        "improvement_pct",
        "kernel",
        "solution",
        "workspace_bytes",
        "exact_survivors",
        "candidates",
    ]
    with open(RES / "CROSS_LIBRARY_GEMM_SCOREBOARD.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(wins)
    table = [
        "| Shape | Activation | QIR2.1 EXACT ms | hipBLASLt EXACT ms | Δ% | Kernel | Workspace | Exact/Cand |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for x in wins:
        table.append(
            f"| {x['shape']} | {x['activation']} | {f(x['rocblas_exact_ms'])} | "
            f"{f(x['best_hipblaslt_ms'])} | {f(x['improvement_pct'])} | "
            f"`{x['kernel']}` | {x['workspace_bytes']} | {x['exact_survivors']}/{x['candidates']} |"
        )
    report = f"""# Q30 — hipBLASLt Quality-Constrained GEMM & Layout Qualification

## A. Backend competition summary

Source RCA established that negative rocBLAS solution IDs are **Tensile**
(`-idx-11`) and positive IDs are **hipBLASLt** (`idx+1`); gfx1100 is not a
default-hipBLASLt architecture. QIR2.1 EXACT is therefore Tensile, and this
work package is a genuine cross-library comparison.

{chr(10).join(table) if wins else "No Q30 GPU candidate data was collected in the remaining GPU budget."}

## B. Enumeration coverage

- Per-shape candidate cap: 128 (ALL-compatible + heuristic union, deduplicated
  by solution name/workspace).
- Numeric gate: raw byte equality to the stock PyTorch BF16 reference and
  repeat determinism; only bitwise survivors are benchmarked.
- Workspace budgets: 0/32/128/256/512 MiB on representative shapes.
- Full model integration was **not** run for Q30 because QIR2.1 P0 GPU
  experiments had priority; no Q30 candidate is admitted to the runtime.

## C. Layout (TN/NN)

NN cases use a pre-transposed weight (`W' = W^T`, exact BF16 bit copy) and a
different descriptor. Results are in `CROSS_LIBRARY_GEMM_SCOREBOARD.csv`
(`mode=nn`) and `EXTENDED_16384.json`. A layout candidate is only meaningful
if it is bitwise and beats the QIR2.1 TN/Tensile EXACT for the same shape.

## D. Verdict

`{status}`. No change to the QIR2.1 delivery table or production default.
"""
    (REP / "FINAL_REPORT_ZH.md").write_text(report)
    print("Q30_SUMMARY", status, len(wins), "tn", len(nn), "nn")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
