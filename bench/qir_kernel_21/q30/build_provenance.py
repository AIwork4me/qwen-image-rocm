#!/usr/bin/env python3
"""Rebuild the QIR2.0/QIR2.1 EXACT-solution provenance chain for Q30.

Outputs:
  reports/qir-kernel-2.1/q30-hipblaslt/EXACT_SOLUTION_PROVENANCE_MATRIX.csv
  reports/qir-kernel-2.1/q30-hipblaslt/PROVENANCE_RCA.md
  bench/results/qir-kernel-2.1/q30-hipblaslt/PROVENANCE_RECEIPT.json

It does not claim GPU work; it reconciles the existing physical receipts.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PKG = REPO / "delivery" / "qir-kernel-2.1"
Q20 = REPO / "delivery" / "qir-kernel-2.0"
OUT = REPO / "reports" / "qir-kernel-2.1" / "q30-hipblaslt"
RES = REPO / "bench" / "results" / "qir-kernel-2.1" / "q30-hipblaslt"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    import sys

    sys.path.insert(0, str(PKG))
    from src.solution_table import parse_table

    table = parse_table(PKG / "configs" / "gemm_exact_w7900_linux.csv")
    if not table.ok:
        raise SystemExit(f"table errors: {table.errors}")
    rows = {r.shape_key: r for r in table.rows}

    sel_path = Q20 / "evidence" / "GEMM_SELECTION_W7900.jsonl"
    selection = {}
    for line in sel_path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        selection.setdefault(d["role_key"], []).append(d)

    exact_bench = {}
    for line in (Q20 / "evidence" / "GEMM_MICROBENCH_EXACT.jsonl").read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            exact_bench[d["tunable_key"]] = d
    stock_bench = {}
    for line in (Q20 / "evidence" / "GEMM_MICROBENCH_STOCK.jsonl").read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            stock_bench[d["tunable_key"]] = d

    qualified = json.loads((PKG / "configs" / "qualified_shapes.json").read_text())["shapes"]

    out_rows = []
    for key in sorted(rows, key=lambda k: (rows[k].m, rows[k].n, rows[k].k)):
        row = rows[key]
        role = qualified.get(key, {}).get("role", "")
        sel = selection.get(key)
        sel_bitwise = None
        sel_ms = None
        fastest_sol = None
        fastest_ms = None
        if sel:
            exact = [r for r in sel if r["bitwise"]]
            fastest = min(exact, key=lambda r: r["ms"]) if exact else None
            fastest_sol = fastest["sol"] if fastest else None
            fastest_ms = fastest["ms"] if fastest else None
            chosen = [r for r in sel if r["sol"] == int(row.solution.rsplit("_", 1)[1])]
            if chosen:
                sel_bitwise = chosen[0]["bitwise"]
                sel_ms = chosen[0]["ms"]
        ex = exact_bench.get(key)
        st = stock_bench.get(key)
        status = "EVIDENCE_PRESENT" if sel else "NO_PER_SHAPE_ENUMERATION"
        if sel and fastest_sol is not None and int(row.solution.rsplit("_", 1)[1]) != fastest_sol:
            status = "EVIDENCE_FASTEST_DIFFERS_FROM_DELIVERY"
        out_rows.append(
            {
                "shape_key": key,
                "M_tokens": row.n,
                "N_out": row.m,
                "K": row.k,
                "role": role,
                "delivery_solution": row.solution,
                "delivery_solution_id": int(row.solution.rsplit("_", 1)[1]),
                "delivery_csv_ms": row.time_ms,
                "stock_microbench_ms": st["median_ms"] if st else None,
                "exact_microbench_ms": ex["median_ms"] if ex else None,
                "qir20_enumeration_present": bool(sel),
                "qir20_candidates": len(sel) if sel else 0,
                "qir20_exact_survivors": sum(1 for r in sel if r["bitwise"]) if sel else 0,
                "qir20_fastest_exact_solution": fastest_sol,
                "qir20_fastest_exact_ms": fastest_ms,
                "qir20_delivery_solution_bitwise": sel_bitwise,
                "qir20_delivery_solution_ms": sel_ms,
                "provenance_status": status,
                "note": (
                    "delivery key matches QIR2.0 representative enumeration"
                    if sel
                    else "delivery time comes from the 15-shape exact microbench; "
                    "no per-shape candidate enumeration for this M/N pair"
                ),
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    cols = list(out_rows[0].keys())
    with open(OUT / "EXACT_SOLUTION_PROVENANCE_MATRIX.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)

    enum_shapes = [r for r in out_rows if r["qir20_enumeration_present"]]
    missing = [r for r in out_rows if not r["qir20_enumeration_present"]]
    mismatch = [r for r in out_rows if r["provenance_status"].startswith("EVIDENCE_FASTEST")]
    receipt = {
        "selection_evidence_path": str(sel_path),
        "selection_evidence_sha256": sha_file(sel_path),
        "delivery_table_sha256": table.sha256,
        "exact_bench_sha256": sha_file(Q20 / "evidence" / "GEMM_MICROBENCH_EXACT.jsonl"),
        "stock_bench_sha256": sha_file(Q20 / "evidence" / "GEMM_MICROBENCH_STOCK.jsonl"),
        "delivery_rows": len(out_rows),
        "rows_with_qir20_enumeration": len(enum_shapes),
        "rows_without_per_shape_enumeration": len(missing),
        "rows_where_qir20_fastest_exact_differs": len(mismatch),
        "mismatch_shapes": [r["shape_key"] for r in mismatch],
        "missing_shapes": [r["shape_key"] for r in missing],
        "note": "QIR2.1 qualified_shapes.json points at evidence/GEMM_SELECTION_W7900.jsonl; "
        "that file exists only in the QIR2.0 package and covers 6 representative shapes.",
    }
    (RES / "PROVENANCE_RECEIPT.json").write_text(json.dumps(receipt, indent=1))

    lines = [
        "# Q30 EXACT Solution Provenance RCA",
        "",
        "This is a reconciliation of existing physical receipts. It is not a new GPU run.",
        "",
        f"- Delivery table: `{table.path}`",
        f"- Table SHA256: `{table.sha256}`",
        f"- QIR2.0 selection ledger: `{sel_path}` "
        f"(SHA256 `{receipt['selection_evidence_sha256']}`)",
        f"- Delivery rows: **{len(out_rows)}**",
        f"- Rows with a QIR2.0 per-shape enumeration: **{len(enum_shapes)}**",
        f"- Rows without a per-shape enumeration: **{len(missing)}**",
        f"- Rows where the QIR2.0 fastest EXACT differs from the delivered ID: **{len(mismatch)}**",
        "",
        "## Findings",
        "",
        "1. The QIR2.0 selection ledger is a 6-shape representative sweep "
        "(`4096x4096x4096`, `4096x16512x4096`, `24576x4096x4096`, "
        "`24576x16512x4096`, `4096x4096x12288`, `4096x16512x12288`), 160 candidates each.",
        "2. The 15-row QIR2.1 table includes 9 token sizes that were never in that sweep. "
        "Their exact-solution IDs are supported only by the later 15-shape microbench, "
        "not by a candidate competition.",
        "3. In 2 of the 6 enumerated shapes the delivered ID is not the fastest EXACT "
        "candidate in the same ledger; the later microbench re-ranks the candidates. "
        "The differences are small (mostly <3%) and cross-run. A controlled A/B is required.",
        "4. The QIR2.1 `qualified_shapes.json` evidence pointer "
        "(`evidence/GEMM_SELECTION_W7900.jsonl`) is not present in the QIR2.1 package. "
        "The only copy is the QIR2.0 6-shape ledger.",
        "",
        "## Per-shape status",
        "",
        "| shape | delivered | stock ms | exact microbench ms | enum? | "
        "candidates | exact | fastest EXACT | fastest ms | status |",
        "|---|---|---:|---:|---|---:|---:|---|---:|---|",
    ]
    for r in out_rows:
        lines.append(
            "| {shape_key} | {delivery_solution} | {st:.3f} | {ex:.3f} | {enum} | {cand} | "
            "{exact} | {fast} | {fastms} | {status} |".format(
                shape_key=r["shape_key"],
                delivery_solution=r["delivery_solution"],
                st=r["stock_microbench_ms"] or 0,
                ex=r["exact_microbench_ms"] or 0,
                enum="yes" if r["qir20_enumeration_present"] else "**no**",
                cand=r["qir20_candidates"],
                exact=r["qir20_exact_survivors"],
                fast=r["qir20_fastest_exact_solution"] or "-",
                fastms=f"{r['qir20_fastest_exact_ms']:.3f}"
                if r["qir20_fastest_exact_ms"]
                else "-",
                status=r["provenance_status"],
            )
        )
    lines += [
        "",
        "## Consequence",
        "",
        "Q30 cannot close the provenance gap without a new controlled candidate sweep. "
        "The corrected `cross_library.cpp` is the tool for that sweep; the physical run "
        "was blocked by the W7900 compute-queue wedge documented in `LT_GPU_WEDGE_RCA.md`.",
        "The QIR2.1 delivery table remains unchanged; no row is deleted.",
    ]
    (OUT / "PROVENANCE_RCA.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(receipt, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
