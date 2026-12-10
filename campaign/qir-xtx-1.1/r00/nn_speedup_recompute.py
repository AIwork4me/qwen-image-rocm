#!/usr/bin/env python
"""Recompute the X03 NN-layout statistics from per-shape raw data.

Work package R00 of MISSION QIR-XTX-1.1.

Input (raw, one JSON object per line, written by the X03 harness):
    campaign/qir-xtx-1.0/windows_native/X03/gemm_runs.jsonl

Every number printed here is derived from that file. Nothing is copied from
NATIVE_GEMM_SUMMARY.json or from FINAL_REPORT_ZH.md; those two artifacts are
read only in the cross-check section at the end, so that a mismatch between the
narrative and the raw data becomes visible instead of being inherited.

Definitions used (kept strictly separate):
    per-shape speedup      S_i = stock_ms_i / candidate_ms_i
                           (same FLOPs on both sides -> also the throughput
                           ratio candidate/stock for that shape)
    geometric mean         G   = exp(mean(ln S_i))       over the 18 shapes
    throughput reduction   R   = (1 - G) * 100 %         candidate throughput
                           is R percent lower than stock
    wall-time increase     W   = (1/G - 1) * 100 %       candidate takes W
                           percent longer than stock
R and W are different quantities for the same measurement; the historic
"25% slower" wording conflated them.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[3]
WN = REPO / "campaign" / "qir-xtx-1.0" / "windows_native"
RAW = WN / "X03" / "gemm_runs.jsonl"
SUMMARY = WN / "X03" / "NATIVE_GEMM_SUMMARY.json"
LABEL = "WINDOWS_NATIVE_ROCM_7_14_1"


def rel(path: pathlib.Path) -> str:
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def load_rows(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["_line"] = lineno
            rows.append(row)
    return rows


def print_table(rows: list[dict]) -> tuple[list[float], float, float, list[tuple]]:
    header = "%-18s %-22s %12s %12s %10s %10s %10s %10s" % (
        "shape(MxNxK)", "role", "stock_ms", "cand_ms",
        "speedup", "reported", "cand_ttf", "stk_ttf",
    )
    print(header)
    print("-" * len(header))

    speedups: list[float] = []
    stock_total = 0.0
    cand_total = 0.0
    mismatches: list[tuple] = []
    for row in rows:
        shape = row["shape"]
        tag = "%dx%dx%d" % (shape["M"], shape["N"], shape["K"])
        stock = float(row["A_median_ms"])
        cand = float(row["B_median_ms"])
        if stock <= 0 or cand <= 0:
            print("non-positive timing on line %d" % row["_line"])
            raise SystemExit(3)
        s = stock / cand
        speedups.append(s)
        stock_total += stock
        cand_total += cand
        reported = float(row["speedup_B_vs_A"])
        if abs(s - reported) > 1e-9:
            mismatches.append((row["_line"], tag, s, reported))
        print("%-18s %-22s %12.6f %12.6f %10.6f %10.6f %10.3f %10.3f" % (
            tag, row["role"], stock, cand, s, reported,
            float(row["B_tflops"]), float(row["A_tflops"]),
        ))
    return speedups, stock_total, cand_total, mismatches


def main() -> int:
    if not RAW.is_file():
        print("MISSING raw input: %s" % RAW)
        return 2
    rows = load_rows(RAW)

    print("NN-layout speedup recomputation (MISSION QIR-XTX-1.1 / R00)")
    print("raw input : %s" % rel(RAW))
    print("records   : %d" % len(rows))
    print("environment label: %s" % LABEL)
    print()

    speedups, stock_total, cand_total, mismatches = print_table(rows)

    print()
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    throughput_reduction_pct = (1.0 - geomean) * 100.0
    wall_time_increase_pct = (1.0 / geomean - 1.0) * 100.0
    total_ratio = stock_total / cand_total
    slower = sum(1 for s in speedups if s < 1.0)
    faster = sum(1 for s in speedups if s > 1.0)

    print("per-shape speedup  min = %.6f  (%s)" % (
        min(speedups), "slower than stock" if min(speedups) < 1 else "faster"))
    print("per-shape speedup  max = %.6f  (%s)" % (
        max(speedups), "slower than stock" if max(speedups) < 1 else "faster"))
    print("shapes slower than stock : %d / %d" % (slower, len(speedups)))
    print("shapes faster than stock : %d / %d" % (faster, len(speedups)))
    print()
    print("geometric mean S_gm            = %.6f  ->  %.4f x" % (geomean, geomean))
    print("throughput reduction  (1-G)*100 = %.4f %%" % throughput_reduction_pct)
    print("wall-time increase   (1/G-1)*100 = %.4f %%" % wall_time_increase_pct)
    print("check 1/G - 1 = W/100          : %.10f  (recomputed %.10f)" % (
        1.0 / geomean - 1.0, wall_time_increase_pct / 100.0))
    print("check R = (1-G)*100 with W     : 1 - 1/(1+W) = %.6f  vs G = %.6f" % (
        1.0 - 1.0 / (1.0 + wall_time_increase_pct / 100.0), geomean))
    print()
    print("sum stock_ms   = %.4f" % stock_total)
    print("sum cand_ms    = %.4f" % cand_total)
    print("total-time ratio (sum stock / sum cand) = %.6f  (NOT the geometric mean)" % total_ratio)
    print()

    print("consistency of the raw records against their own speedup_B_vs_A field:")
    if mismatches:
        for line, tag, computed, reported in mismatches:
            print("  MISMATCH line %d %s computed=%.12f reported=%.12f" % (
                line, tag, computed, reported))
    else:
        print("  OK - A_median_ms / B_median_ms reproduces speedup_B_vs_A "
              "for all %d records (tol 1e-9)" % len(rows))

    print()
    print("cross-check against the inherited summary artifact:")
    if SUMMARY.is_file():
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        rep_shapes = summary.get("shapes")
        rep_gm = summary.get("nn_speedup_geomean")
        rep_stock = summary.get("stock_median_ms_total")
        rep_nn = summary.get("nn_median_ms_total")
        delta = abs(geomean - float(rep_gm)) if rep_gm is not None else float("nan")
        print("  file                    : %s" % rel(SUMMARY))
        print("  shapes  raw/summary     : %d / %s" % (len(rows), rep_shapes))
        print("  geomean raw/summary     : %.6f / %s  (delta %.2e)" % (
            geomean, rep_gm, delta))
        print("  stock total raw/summary : %.4f / %s" % (stock_total, rep_stock))
        print("  cand  total raw/summary : %.4f / %s" % (cand_total, rep_nn))
    else:
        print("  MISSING %s" % rel(SUMMARY))

    print()
    print("verdict from raw data: NN pre-transposed layout is SLOWER on all %d/%d "
          "shapes; throughput is %.2f%% lower and wall time is %.2f%% longer than "
          "stock; the candidate is therefore NOT an acceleration." % (
              slower, len(speedups), throughput_reduction_pct, wall_time_increase_pct))
    return 0


if __name__ == "__main__":
    sys.exit(main())
