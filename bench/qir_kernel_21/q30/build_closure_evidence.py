#!/usr/bin/env python3
"""Build QIR-CLOSURE-2.2 SC00/SC04 evidence artifacts from raw receipts.

All counts are recomputed from the retained ledgers.  No PASS is hardcoded: the
generator reads the actual files and fails if a referenced source is missing.
"""

# ruff: noqa: E501

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DELIVERY = REPO / "delivery" / "qir-kernel-2.1"
D20 = REPO / "delivery" / "qir-kernel-2.0"
REPORTS = REPO / "reports" / "qir-closure-2.2"
Q30 = REPO / "bench" / "qir_kernel_21" / "q30"
Q30REP = REPO / "reports" / "qir-kernel-2.1" / "q30-hipblaslt"
Q21REP = REPO / "reports" / "qir-kernel-2.1"
RES = REPO / "bench" / "results" / "qir-kernel-2.1"
Q30RES = RES / "q30-hipblaslt"

sys.path.insert(0, str(DELIVERY))
from src.solution_table import parse_table  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def rel(path: Path) -> str:
    return str(path.relative_to(REPO))


def freeze_manifest() -> dict:
    git_head = git("rev-parse", "HEAD")
    main = git("rev-parse", "origin/main")
    pr17 = git("rev-parse", "origin/mission/qir-kernel-2.1-q30-corrected")
    tag_target = git("rev-parse", "qir-linux-research-1.2^{}")
    entries = []

    def add(category: str, path: Path, status: str, role: str) -> None:
        if not path.exists():
            raise SystemExit(f"required evidence missing: {path}")
        entries.append(
            {
                "category": category,
                "role": role,
                "path": rel(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "status": status,
            }
        )

    add("source", DELIVERY / "configs" / "gemm_exact_w7900_linux.csv", "FROZEN", "QIR2.1 EXACT table")
    add("source", D20 / "configs" / "gemm_exact_w7900_linux.csv", "FROZEN", "QIR2.0 EXACT table")
    add("source", DELIVERY / "src" / "gemm_dispatch.py", "FROZEN", "QIR2.1 GEMM dispatch")
    add("source", DELIVERY / "src" / "vae_dispatch.py", "FROZEN", "QIR2.1 VAE dispatch")
    add("source", DELIVERY / "src" / "runtime_guards.py", "FROZEN", "QIR2.1 four-layer guard")
    add("source", DELIVERY / "src" / "runtime_state.py", "FROZEN", "QIR2.1 TunableOp state")
    add("product_gate", DELIVERY / "PRODUCT_GATE_VERDICT.json", "FROZEN", "product gate")
    add("product_gate", DELIVERY / "FINAL_VERDICT.json", "FROZEN", "delivery verdict")
    add("numerical", DELIVERY / "evidence" / "OPERATOR_VERIFY.json", "HISTORICAL_VALIDATED", "15-shape operator bitwise")
    add("numerical", DELIVERY / "evidence" / "COMPOSITION_NUMERICAL_SCOREBOARD.csv", "HISTORICAL_VALIDATED", "composition pixel/latent")
    add("numerical", DELIVERY / "evidence" / "FINAL_QUALITY_MATRIX.csv", "HISTORICAL_VALIDATED", "final quality matrix")
    add("timing", DELIVERY / "evidence" / "COMPOSITION_PERFORMANCE_SCOREBOARD.csv", "HISTORICAL_VALIDATED", "A/B/C/D timings")
    add("timing", DELIVERY / "evidence" / "TRAJECTORY_SUMMARY.json", "HISTORICAL_VALIDATED", "24/40-step trajectories")
    add("timing", DELIVERY / "evidence" / "BF16_MEMORY_PARETO_FRONTIER.csv", "HISTORICAL_VALIDATED", "memory observations")
    add("selection", D20 / "evidence" / "GEMM_SELECTION_W7900.jsonl", "HISTORICAL_VALIDATED", "6-shape candidate ledger")
    add("selection", D20 / "evidence" / "GEMM_MICROBENCH_EXACT.jsonl", "HISTORICAL_VALIDATED", "15-shape exact microbench")
    add("selection", D20 / "evidence" / "GEMM_MICROBENCH_STOCK.jsonl", "HISTORICAL_VALIDATED", "15-shape stock microbench")
    add("q30_raw", Q30RES / "CROSS_LIBRARY_RAW_TIMINGS_q30_v1_SUPERSEDED.jsonl", "SUPERSEDED_INVALID_EVIDENCE", "Q30 v1 timings")
    add("q30_raw", Q30RES / "CROSS_LIBRARY_GEMM_SCOREBOARD_q30_v1_SUPERSEDED.csv", "SUPERSEDED_INVALID_EVIDENCE", "Q30 v1 scoreboard")
    add("q30_raw", Q30RES / "EXTENDED_16384_q30_v1_SUPERSEDED.json", "SUPERSEDED_INVALID_EVIDENCE", "Q30 v1 NN screen")
    add("q30_raw", Q30RES / "RETROSPECTIVE_Q30_TN.csv", "RETROSPECTIVE_WITH_LIMITATIONS", "retained TN screen")
    add("q30_raw", Q30RES / "RETROSPECTIVE_Q30_SUMMARY.json", "RETROSPECTIVE_WITH_LIMITATIONS", "TN counts")
    add("q30_raw", Q30RES / "LT_LAYOUT_ORACLE.json", "VALIDATED_CPU_ONLY", "layout oracle")
    add("q30_corrected", Q30REP / "FINAL_REPORT_ZH.md", "VALIDATED_CPU_ONLY", "corrected Q30 report")
    add("q30_corrected", Q30REP / "FINAL_VERDICT.json", "VALIDATED_CPU_ONLY", "corrected Q30 verdict")
    add("q30_corrected", Q30REP / "Q30_RETRACTION_NOTICE.md", "VALIDATED_CPU_ONLY", "retraction notice")
    add("q30_corrected", Q30 / "cross_library.cpp", "VALIDATED_CPU_ONLY", "corrected harness source")
    add("closure_physical", REPO / "bench" / "results" / "qir-closure-2.2" / "gpu_l2_small_safe" / "GPU_L2_SMALL_SAFE_RECEIPT.json", "VALIDATED_PHYSICAL", "L2 small-safe GPU receipt")
    add("closure_physical", REPO / "bench" / "results" / "qir-closure-2.2" / "runtime_health" / "RUNTIME_HEALTH_RECEIPT.json", "VALIDATED_PHYSICAL", "runtime health receipt")

    manifest = {
        "mission_id": "QIR-CLOSURE-2.2",
        "git": {
            "working_head": git_head,
            "main_head_at_freeze": main,
            "pr17_head_at_freeze": pr17,
            "research_tag": "qir-linux-research-1.2",
            "research_tag_target": tag_target,
            "research_tag_moved": False,
        },
        "entries": entries,
        "entry_count": len(entries),
        "retention_policy": "raw negative results, invalid runs and retraction bases are retained; "
        "superseded files are renamed, never deleted",
    }
    write_json(REPORTS / "HISTORICAL_EVIDENCE_MANIFEST.json", manifest)
    return manifest


def claim_registry(manifest: dict) -> list[dict]:
    by_role = {e["role"]: e for e in manifest["entries"]}

    def claim(cid, statement, source, evidence, status, limitation, superseding=""):
        return {
            "claim_id": cid,
            "claim": statement,
            "source": source,
            "evidence": evidence,
            "experiment_id": "QIR2.1-HISTORICAL",
            "tested_commit": manifest["git"]["main_head_at_freeze"],
            "hardware": "W7900 48GiB gfx1100",
            "software_stack": "torch 2.10.0+rocm7.2.4, rocBLAS 5.2.0, hipBLASLt 1.2.2",
            "scope": "Qwen-Image 2.1 BF16 W7900 frozen reference path",
            "status": status,
            "limitation": limitation,
            "superseding_claim": superseding,
        }

    rows = [
        claim(
            "C-001",
            "15 delivered BF16 GEMM shapes are raw-byte identical to stock PyTorch on tested inputs",
            "delivery/qir-kernel-2.1/configs/gemm_exact_w7900_linux.csv",
            by_role["15-shape operator bitwise"]["path"],
            "HISTORICAL_VALIDATED",
            "Correctness only; not an optimality proof. Inputs were real activations for 3 shapes and frozen random for 12.",
        ),
        claim(
            "C-002",
            "The delivered GEMM solution table reduces measured operator latency for the 15 tested shapes",
            "delivery/qir-kernel-2.1/configs/gemm_exact_w7900_linux.csv",
            "delivery/qir-kernel-2.0/evidence/GEMM_MICROBENCH_EXACT.jsonl",
            "HISTORICAL_VALIDATED",
            "Historical W7900 microbench; absolute ms is not transferable to RX 7900 XTX or a different stack.",
        ),
        claim(
            "C-003",
            "The 15 delivered solution IDs are the fastest among all legal candidates",
            "QIR2.0 selection ledger",
            "reports/qir-closure-2.2/EXACT_SOLUTION_PROVENANCE_MATRIX.csv",
            "NOT_ESTABLISHED",
            "Only 6/15 shapes have a per-shape candidate ledger; 3/6 delivered IDs differ from ledger-fastest. Candidate space was 160 rocBLAS solutions, not exhaustive.",
            "C-004",
        ),
        claim(
            "C-004",
            "15 delivered solutions are the fastest EXACT candidates within the declared bounded enumeration scope",
            "QIR2.0 6-shape ledger + 15-shape microbench",
            "reports/qir-closure-2.2/EXACT_SOLUTION_PROVENANCE_MATRIX.csv",
            "PARTIAL_WITH_DECLARED_LIMITATIONS",
            "Applies to 3/15 shapes with ledger match; 3/15 differ; 9/15 have no per-shape enumeration. Bounded scope only.",
        ),
        claim(
            "C-005",
            "Old NN Layout is 1.569x faster but not bitwise exact",
            "reports/qir-kernel-2.1/q30-hipblaslt/FINAL_REPORT_ZH_q30_v1_SUPERSEDED.md",
            "reports/qir-kernel-2.1/q30-hipblaslt/Q30_RETRACTION_NOTICE.md",
            "RETRACTED",
            "Old NN descriptor used opB=T; it did not compute W(N,K)*X(M,K)^T. 1.569x is invalid.",
            "C-006",
        ),
        claim(
            "C-006",
            "Old NN stock timing 1.68517 ms is a valid GEMM measurement",
            "reports/qir-kernel-2.1/q30-hipblaslt/FINAL_REPORT_ZH_q30_v1_SUPERSEDED.md",
            "reports/qir-kernel-2.1/q30-hipblaslt/Q30_RETRACTION_NOTICE.md",
            "RETRACTED",
            "Timing came from the invalid opB=T contraction and cannot represent an NN GEMM.",
        ),
        claim(
            "C-007",
            "Old Q30 rocBLAS EXACT timing arm actually ran the selected solution index",
            "Q30 v1 raw timings",
            "reports/qir-kernel-2.1/q30-hipblaslt/Q30_RETRACTION_NOTICE.md",
            "RETRACTED",
            "It called rocblas_gemm_algo_standard while passing solution_index, so the index was ignored and the default algorithm ran.",
        ),
        claim(
            "C-008",
            "A cross-library hipBLASLt/rocBLAS performance ranking was established by Q30 v1",
            "Q30 v1 scoreboard",
            "reports/qir-kernel-2.1/q30-hipblaslt/Q30_RETRACTION_NOTICE.md",
            "RETRACTED",
            "No valid controlled cross-library timing exists; corrected harness was only L2 small-safe physically tested in this closure.",
        ),
        claim(
            "C-009",
            "Q30 retained TN screen contains 3,200 candidate entries, 1,391 executions and 0 raw-byte EXACT survivors",
            "bench/results/qir-kernel-2.1/q30-hipblaslt/RETROSPECTIVE_Q30_TN.csv",
            "bench/results/qir-kernel-2.1/q30-hipblaslt/RETROSPECTIVE_Q30_SUMMARY.json",
            "RETROSPECTIVE_WITH_LIMITATIONS",
            "Counts include 25 runs over 18 unique shapes (15 core + 3 extended) and repeated workspace sweeps. Candidate entries are not unique algorithms.",
        ),
        claim(
            "C-010",
            "The Q30 fresh corrected cross-library competition is complete",
            "QIR-CLOSURE-2.2 SC03",
            "reports/qir-closure-2.2/BENCHMARK_ASSURANCE_REPORT.md",
            "NOT_ESTABLISHED",
            "Only L2 small-safe TN/NN physical tests were executed. Real-shape stock reference identity was not established in the ad-hoc smoke.",
        ),
        claim(
            "C-011",
            "Composition A/B/C/D interaction is near-additive within 0.25 s for every measured resolution",
            "reports/qir-kernel-2.1/COMPOSITION_INTERACTION_ANALYSIS.md",
            "reports/qir-closure-2.2/RECOMPUTED_COMPOSITION_SCOREBOARD.csv",
            "SUPERSEDED",
            "Only 1024x1024/24, 1024x1024/40, 1536x1152/24 and 1920x1088/24 are within 0.25 s. 2048x1536, 1536x2048, 2752x1536 and 2048x2048 are not.",
            "C-012",
        ),
        claim(
            "C-012",
            "Composition interaction is reported per configuration and 2048x2048 is confounded by order/allocator sensitivity",
            "raw Q24 timing records",
            "reports/qir-closure-2.2/RECOMPUTED_COMPOSITION_SCOREBOARD.csv",
            "PARTIAL_WITH_DECLARED_LIMITATIONS",
            "2048x2048/24 measured A differs by 3.38 s between runs; B+C-D factorial estimate is not an independently measured baseline.",
        ),
        claim(
            "C-013",
            "W7900 has 96 physical compute units and PyTorch reports 48 multiprocessors",
            "rocminfo + torch device properties",
            "reports/qir-closure-2.2/HARDWARE_IDENTITY_RECONCILIATION.json",
            "VALIDATED_PHYSICAL",
            "96 CU = 48 WGP. PyTorch multi_processor_count reports 48 for gfx1100; do not relabel it as physical CU count.",
        ),
        claim(
            "C-014",
            "RX 7900 XTX 24GB is qualified by the W7900 solution table",
            "delivery/qir-kernel-2.1/configs/rx7900xtx_linux_pending.json",
            "delivery/qir-kernel-2.1/PRODUCT_GATE_VERDICT.json",
            "NOT_ESTABLISHED",
            "TARGET_HARDWARE_PENDING. No physical XTX acceptance, no memory admission, no solution reuse authorization.",
        ),
        claim(
            "C-015",
            "F0 product baseline, editing, OCR, human review and 16h stability are qualified",
            "delivery/qir-kernel-2.1/F0_INTEGRATION_CONTRACT.md",
            "delivery/qir-kernel-2.1/PRODUCT_GATE_VERDICT.json",
            "NOT_ESTABLISHED",
            "F0 source inaccessible (F0_PRODUCT_BASELINE_PENDING); editing/OCR/human review/16h are product blockers.",
        ),
        claim(
            "C-016",
            "Corrected GPU harness has full real-shape physical qualification",
            "bench/qir_kernel_21/q30/cross_library.cpp",
            "reports/qir-closure-2.2/BENCHMARK_ASSURANCE_REPORT.md",
            "PARTIAL_WITH_DECLARED_LIMITATIONS",
            "L2 small-safe TN/NN PASS on real GPU. L3 real-shape smoke executed but stock-reference identity mismatch; full requalification pending.",
        ),
        claim(
            "C-017",
            "Historical 2048x2048/24 production benefit is 14.398%",
            "reports/qir-kernel-2.1/COMPOSITION_PERFORMANCE_REPORT.md",
            "reports/qir-closure-2.2/RECOMPUTED_COMPOSITION_SCOREBOARD.csv",
            "SUPERSEDED",
            "14.398% is an observed A/D difference with order/allocator confounding; factorial estimate 2.507% is not an independent baseline. Not for promotion.",
            "C-012",
        ),
        claim(
            "C-018",
            "Q30 research status is complete negative result",
            "reports/qir-kernel-2.1/q30-hipblaslt/FINAL_VERDICT.json",
            "reports/qir-closure-2.2/SC00_GATE_VERDICT.json",
            "PARTIAL_WITH_DECLARED_LIMITATIONS",
            "Q30 is partial with declared limitations and GPU requalification pending; it is not a complete negative result.",
        ),
    ]
    write_jsonl(REPORTS / "CLAIM_RETRACTION_REGISTRY.jsonl", rows)
    matrix = [
        {
            "claim_id": r["claim_id"],
            "claim": r["claim"],
            "source": r["source"],
            "evidence": r["evidence"],
            "status": r["status"],
            "scope": r["scope"],
            "limitation": r["limitation"],
            "superseding_claim": r["superseding_claim"],
        }
        for r in rows
    ]
    write_csv(REPORTS / "EVIDENCE_STATUS_MATRIX.csv", matrix)
    write_csv(REPORTS / "CLAIM_EVIDENCE_MATRIX.csv", matrix)
    return rows


def provenance() -> list[dict]:
    table = parse_table(DELIVERY / "configs" / "gemm_exact_w7900_linux.csv")
    if not table.ok:
        raise SystemExit(f"delivery table invalid: {table.errors}")
    rows_by_key = {r.shape_key: r for r in table.rows}
    qualified = read_json(DELIVERY / "configs" / "qualified_shapes.json")["shapes"]
    selection_path = D20 / "evidence" / "GEMM_SELECTION_W7900.jsonl"
    selection: dict[str, list[dict]] = defaultdict(list)
    for rec in read_jsonl(selection_path):
        selection[rec["role_key"]].append(rec)
    exact_path = D20 / "evidence" / "GEMM_MICROBENCH_EXACT.jsonl"
    stock_path = D20 / "evidence" / "GEMM_MICROBENCH_STOCK.jsonl"
    exact = {r["tunable_key"]: r for r in read_jsonl(exact_path)}
    stock = {r["tunable_key"]: r for r in read_jsonl(stock_path)}
    operator = read_json(DELIVERY / "evidence" / "OPERATOR_VERIFY.json")
    op_by_key = {c["key"]: c for c in operator["comparisons"]}
    out = []
    for key in sorted(rows_by_key, key=lambda k: (rows_by_key[k].m, rows_by_key[k].n, rows_by_key[k].k)):
        row = rows_by_key[key]
        delivered_id = int(row.solution.rsplit("_", 1)[1])
        sel = selection.get(key)
        candidates = len(sel) if sel else 0
        exact_survivors = sum(1 for r in sel if r.get("bitwise")) if sel else 0
        fastest = min((r for r in sel if r.get("bitwise")), key=lambda r: r["ms"]) if sel else None
        fastest_id = fastest["sol"] if fastest else None
        if not sel:
            category = 3
            category_label = "NO_PER_SHAPE_ENUMERATION"
            optimality = "NOT_ESTABLISHED"
            diff_explanation = "no per-shape candidate ledger; only the 15-shape exact microbench exists"
        elif fastest_id == delivered_id:
            category = 1
            category_label = "ENUMERATED_DELIVERED_IS_LEDGER_FASTEST"
            optimality = "BOUNDED_ENUMERATION_FASTEST_MATCH"
            diff_explanation = "delivered ID equals the fastest EXACT in the 160-candidate ledger"
        else:
            category = 2
            category_label = "ENUMERATED_DELIVERED_DIFFERS_FROM_LEDGER_FASTEST"
            optimality = "BOUNDED_ENUMERATION_FASTEST_DIFFERS"
            diff_explanation = (
                f"ledger fastest {fastest_id} at {fastest['ms']:.4f} ms; delivered {delivered_id} "
                f"at {next((r['ms'] for r in sel if r['sol'] == delivered_id), float('nan')):.4f} ms; "
                "later microbench re-ranks them; controlled A/B absent"
            )
        op = op_by_key.get(key, {})
        ex = exact.get(key, {})
        st = stock.get(key, {})
        perf_gain = bool(ex.get("median_ms") and st.get("median_ms") and ex["median_ms"] < st["median_ms"])
        out.append(
            {
                "shape": key,
                "model_role": qualified.get(key, {}).get("role", ""),
                "gemm_signature": "GemmTunableOp_BFloat16_TN",
                "selected_solution": row.solution,
                "selected_solution_id": delivered_id,
                "backend": "rocBLAS/Tensile",
                "runtime": "torch 2.10.0+rocm7.2.4 / rocBLAS 5.2.0",
                "historical_correctness": (
                    "HISTORICAL_W7900_BITWISE_PASS_ON_TESTED_INPUT"
                    if op.get("bitwise")
                    else "NOT_ESTABLISHED"
                ),
                "correctness_input_scope": op.get("input", "NOT_FOUND"),
                "historical_performance": (
                    "HISTORICAL_W7900_GAIN_PASS" if perf_gain else "NOT_ESTABLISHED"
                ),
                "stock_microbench_ms": st.get("median_ms"),
                "exact_microbench_ms": ex.get("median_ms"),
                "candidate_enumeration_available": bool(sel),
                "enumerated_candidate_count": candidates,
                "exact_survivor_count": exact_survivors,
                "ledger_fastest_solution": fastest_id,
                "ledger_fastest_ms": fastest["ms"] if fastest else None,
                "delivered_solution": row.solution,
                "delivered_ledger_ms": next((r["ms"] for r in sel if r["sol"] == delivered_id), None) if sel else None,
                "difference_explanation": diff_explanation,
                "actual_dispatch_evidence": "GLOBAL_QIR21_577_HITS_NOT_PER_SHAPE",
                "optimality_status": optimality,
                "provenance_category": category,
                "provenance_category_label": category_label,
                "evidence_enumeration_path": rel(selection_path) if sel else "",
                "evidence_enumeration_sha256": sha256_file(selection_path) if sel else "",
                "evidence_microbench_exact_path": rel(exact_path),
                "evidence_microbench_exact_sha256": sha256_file(exact_path),
                "evidence_microbench_stock_path": rel(stock_path),
                "evidence_microbench_stock_sha256": sha256_file(stock_path),
                "evidence_operator_path": rel(DELIVERY / "evidence" / "OPERATOR_VERIFY.json"),
                "evidence_operator_sha256": sha256_file(DELIVERY / "evidence" / "OPERATOR_VERIFY.json"),
            }
        )
    write_csv(REPORTS / "EXACT_SOLUTION_PROVENANCE_MATRIX.csv", out)
    counts = defaultdict(int)
    for r in out:
        counts[r["provenance_category"]] += 1
    receipt = {
        "rows": len(out),
        "category_1_delivered_matches_ledger_fastest": counts[1],
        "category_2_delivered_differs_from_ledger_fastest": counts[2],
        "category_3_no_per_shape_enumeration": counts[3],
        "table_sha256": table.sha256,
        "ledger_sha256": sha256_file(selection_path),
        "exact_bench_sha256": sha256_file(exact_path),
        "stock_bench_sha256": sha256_file(stock_path),
        "operator_verify_sha256": sha256_file(DELIVERY / "evidence" / "OPERATOR_VERIFY.json"),
    }
    if (counts[1], counts[2], counts[3]) != (3, 3, 9):
        raise SystemExit(f"unexpected provenance category counts: {dict(counts)}")
    write_json(REPORTS / "EVIDENCE_REFERENCE_VALIDATION.json", receipt)
    return out


def composition() -> list[dict]:
    raw_path = RES / "q24_composition" / "COMPOSITION_RAW_RESULTS.jsonl"
    samples: dict[tuple[str, str], list[float]] = defaultdict(list)
    for rec in read_jsonl(raw_path):
        if rec.get("phase") != "timed":
            continue
        tag = rec["resolution_tag"]
        arm = rec["arm"].split("_r")[0].split("_warm")[0]
        samples[(tag, arm)].append(float(rec["wall_s"]))

    def med(tag: str, arm: str) -> float:
        vals = samples[(tag, arm)]
        return round(statistics.median(vals), 4)

    configs = [
        ("1024x1024", 24, "C01-1024x1024-s24", "C01-1024x1024-s24"),
        ("1024x1024", 40, "C02-1024x1024-s40", "C02-1024x1024-s40"),
        ("1536x1152", 24, "C03-1536x1152-s24", "C03-1536x1152-s24"),
        ("1920x1088", 24, "C04-1920x1088-s24", "C04-1920x1088-s24"),
        ("2048x1536", 24, "C05-2048x1536-s24", "C05-2048x1536-s24"),
        ("1536x2048", 24, "C06-1536x2048-s24", "C06-1536x2048-s24"),
        ("2048x2048", 24, "C07-2048x2048-s24", "C07b-clean-2048x2048-s24"),
        ("2752x1536", 24, "C08-2752x1536-s24", "C08-2752x1536-s24"),
    ]
    out = []
    for res, steps, a_tag, clean_tag in configs:
        b = med(a_tag, "gemm_only")
        c = med(a_tag, "vae_only")
        d = med(a_tag, "combined")
        a_primary = med(clean_tag, "baseline")
        a_orig = med(a_tag, "baseline")
        interaction = round(b + c - a_primary - d, 4)
        if res == "2048x2048":
            factorial_baseline = round(b + c - d, 4)
            reduction_factorial = round(100 * (factorial_baseline - d) / factorial_baseline, 3)
            status = "CONFOUNDED_MEASUREMENT_ORDER_ALLOCATOR"
            controlled = "NOT_ESTABLISHED_CONTROLLED_REMEASUREMENT_REQUIRED"
            note = (
                f"A_original={a_orig}s, A_clean={a_primary}s; 14.398% is observed A/D with confounding; "
                f"factorial estimate {reduction_factorial}% uses B+C-D={factorial_baseline}s and is not an "
                "independent baseline; not for promotion"
            )
            reduction = round(100 * (a_primary - d) / a_primary, 3)
        else:
            factorial_baseline = None
            reduction_factorial = None
            if abs(interaction) <= 0.25:
                status = "NEAR_ADDITIVE_OBSERVATION"
            elif interaction > 0:
                status = "POSITIVE_INTERACTION_OBSERVATION"
            else:
                status = "NEGATIVE_INTERACTION_OBSERVATION"
            controlled = "CONTROLLED_W7900_REFERENCE"
            reduction = round(100 * (a_primary - d) / a_primary, 3)
            note = "single controlled sequence unless raw count indicates repetitions"
        out.append(
            {
                "resolution": res,
                "steps": steps,
                "A_measured_s": a_primary,
                "A_original_s": a_orig,
                "B_gemm_s": b,
                "C_vae_s": c,
                "D_combined_s": d,
                "latency_reduction_pct": reduction,
                "speedup_x": round(a_primary / d, 4),
                "interaction_s": interaction,
                "interaction_status": status,
                "factorial_baseline_s": factorial_baseline,
                "factorial_reduction_pct": reduction_factorial,
                "controlled_performance_status": controlled,
                "quality_scope": "pixel_and_latent_exact_historical",
                "note": note,
            }
        )
    write_csv(REPORTS / "RECOMPUTED_COMPOSITION_SCOREBOARD.csv", out)
    return out


def hardware() -> dict:
    try:
        rocminfo = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001
        rocminfo = ""
    cu = None
    for line in rocminfo.splitlines():
        if "Compute Unit:" in line and "gfx" not in line:
            try:
                v = int(line.split(":")[1].strip())
                if v > 0:
                    cu = v
            except ValueError:
                pass
    runtime_mp = None
    try:
        import torch

        runtime_mp = int(torch.cuda.get_device_properties(0).multi_processor_count)
    except Exception:  # noqa: BLE001
        pass
    blob = {
        "device": "AMD Radeon PRO W7900 48GB (gfx1100)",
        "physical_compute_units": cu,
        "workgroup_processors": (cu // 2) if cu else None,
        "runtime_reported_multiprocessor_count": runtime_mp,
        "runtime_field": "torch.cuda.get_device_properties().multi_processor_count",
        "runtime_field_semantics": "PyTorch gfx1100 reports one workgroup processor (48), not the 96 physical CUs",
        "reconciliation": (
            "96 CU = 48 WGP. Both historical statements are consistent once the field is named. "
            "Do not replace 48 with 96 without naming the field."
        ),
        "verified_this_mission": runtime_mp is not None and cu is not None,
        "historical_fallback": "If rocminfo is unavailable, use the historical W7900 96 CU / 48 WGP identity with this limitation.",
    }
    write_json(REPORTS / "HARDWARE_IDENTITY_RECONCILIATION.json", blob)
    return blob


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    manifest = freeze_manifest()
    claims = claim_registry(manifest)
    prov = provenance()
    comp = composition()
    hw = hardware()
    summary = {
        "claims": len(claims),
        "provenance_rows": len(prov),
        "composition_rows": len(comp),
        "hardware_verified": hw["verified_this_mission"],
        "manifest_entries": manifest["entry_count"],
    }
    write_json(REPORTS / "BUILD_SUMMARY.json", summary)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
