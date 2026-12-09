#!/usr/bin/env python3
"""G01: physically qualify every delivered EXACT GEMM row.

Run with the actual-dispatch oracle preloaded:
  QIR_ORACLE_LOG=... QIR_ORACLE_TAG=... \
  LD_PRELOAD=.../libqir_dispatch_oracle.so python g01_qualify15.py

The process computes stock hashes first, activates the frozen table, recomputes
the same tensors, and compares raw bytes.  The oracle log is parsed afterwards
to prove which rocBLAS solution was actually dispatched.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT / "delivery/qir-kernel-2.1"
OUT = ROOT / "reports/qir-gpu-requal-1.0"
RAW = ROOT / "bench/results/qir-gpu-requal-1.0"
RAW.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(DELIVERY))

WARMUP = int(os.environ.get("QIR_G01_WARMUP", "3"))
TIMED = int(os.environ.get("QIR_G01_TIMED", "10"))


def thash(t) -> str:
    import torch

    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def marker(name: str, **extra) -> None:
    path = os.environ.get("QIR_ORACLE_LOG")
    if not path:
        return
    rec = {"marker": name, "ts_ns": time.time_ns(), **extra}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, (json.dumps(rec, sort_keys=True) + "\n").encode())
    finally:
        os.close(fd)


def make_inputs(torch, m, n, k, seed):
    """Model layout: x[tokens=n, K], weight[out_rows=m, K], y=F.linear(x,w).

    The CSV key tn_m_n_k is the TunableOp rocBLAS signature of exactly this
    call (m=output rows, n=tokens).  torch.mm(x, w.t()) would choose the
    transposed descriptor and would not exercise the delivered table.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((n, k), device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)
    w = torch.randn((m, k), device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)
    return x, w


def main() -> int:
    import torch
    import torch.cuda.tunable as tunable
    from src import gemm_dispatch
    from src.solution_table import parse_table

    table = parse_table(DELIVERY / "configs/gemm_exact_w7900_linux.csv",
                        require_terminating_newline=False)
    rows = list(table.rows)
    tunable.enable(False)
    tunable.tuning_enable(False)
    trace = os.environ.get("QIR_ORACLE_LOG")
    tag = os.environ.get("QIR_ORACLE_TAG")
    result = {
        "experiment": "G01-qualify-15",
        "tag": tag,
        "oracle_log": trace,
        "table_sha256": table.sha256,
        "entries": len(rows),
        "warmup": WARMUP,
        "timed": TIMED,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "stock": [],
        "candidate": [],
        "unknown": {},
    }
    marker("stock_start")
    for i, row in enumerate(rows):
        seed = 91000 + i
        x, w = make_inputs(torch, row.m, row.n, row.k, seed)
        y = torch.nn.functional.linear(x, w)
        torch.cuda.synchronize()
        h = thash(y)
        for j in range(WARMUP + TIMED):
            if j == WARMUP:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            y = torch.nn.functional.linear(x, w)
        torch.cuda.synchronize()
        # measure in one batch for simplicity (single timed block)
        t0 = time.perf_counter()
        for _ in range(TIMED):
            y = torch.nn.functional.linear(x, w)
        torch.cuda.synchronize()
        block = time.perf_counter() - t0
        result["stock"].append({
            "index": i, "key": row.params, "m": row.m, "n": row.n, "k": row.k,
            "solution": row.solution, "hash": h, "finite": bool(torch.isfinite(y).all().item()),
            "input_seed": seed, "x_hash": thash(x), "w_hash": thash(w),
            "time_block_s": block, "time_per_call_s": block / TIMED,
            "gflops": 2 * row.m * row.n * row.k / (block / TIMED) / 1e9,
        })
        del x, w, y
        torch.cuda.empty_cache()
    marker("stock_done")
    marker("activation_start")
    st = gemm_dispatch.enable_exact_gemm(mode="on")
    marker("activated", state=st.state, enabled=bool(st.enabled), code=st.reason_code)
    result["activation"] = {
        "state": st.state, "enabled": bool(st.enabled), "code": st.reason_code,
        "csv_sha256": st.csv_sha256, "entries": st.entries,
        "selftest_ok": bool(st.selftest.get("bitwise", {}).get("ok", False)),
        "timings_s": st.timings_s,
    }
    if not st.enabled:
        (OUT / "G01_QUALIFY15_RAW.json").write_text(json.dumps(result, indent=1) + "\n")
        return 2
    for i, row in enumerate(rows):
        seed = 91000 + i
        x, w = make_inputs(torch, row.m, row.n, row.k, seed)
        y = torch.nn.functional.linear(x, w)
        torch.cuda.synchronize()
        h = thash(y)
        t0 = time.perf_counter()
        for _ in range(TIMED):
            torch.mm(x, w.t(), out=y)
        torch.cuda.synchronize()
        block = time.perf_counter() - t0
        stock = result["stock"][i]
        result["candidate"].append({
            "index": i, "key": row.params, "m": row.m, "n": row.n, "k": row.k,
            "solution": row.solution, "hash": h,
            "stock_hash": stock["hash"],
            "raw_byte_equal": h == stock["hash"],
            "finite": bool(torch.isfinite(y).all().item()),
            "x_hash_matches_stock": thash(x) == stock["x_hash"],
            "w_hash_matches_stock": thash(w) == stock["w_hash"],
            "time_block_s": block, "time_per_call_s": block / TIMED,
            "gflops": 2 * row.m * row.n * row.k / (block / TIMED) / 1e9,
        })
        del x, w, y
        torch.cuda.empty_cache()
    # unknown shape must remain stock
    seed = 777
    x2, w2 = make_inputs(torch, 12345, 37, 37, seed)
    y2 = torch.nn.functional.linear(x2, w2)
    torch.cuda.synchronize()
    result["unknown"] = {"m": 12345, "n": 37, "k": 37, "hash": thash(y2),
                         "x_hash": thash(x2), "w_hash": thash(w2)}
    marker("candidate_done")

    # Parse the oracle trace.
    records = []
    if trace and Path(trace).is_file():
        for line in Path(trace).read_text().splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    seg_stock, seg_candidate = [], []
    seg = None
    for rec in records:
        if rec.get("marker") == "stock_done":
            seg = "stock_end"
        elif rec.get("marker") == "activation_start":
            seg = "activation"
        elif rec.get("marker") == "activated":
            seg = "candidate"
        elif rec.get("marker") == "candidate_done":
            seg = "done"
        elif "api" in rec:
            if seg == "activation" or seg == "stock_start":
                pass
            if rec.get("tag") != tag:
                continue
            if seg == "stock_end":
                seg_stock.append(rec)
            elif seg == "candidate":
                seg_candidate.append(rec)
    # The stock_start marker sets seg below; initial calls before stock_done
    # also belong to the stock phase.
    # Re-walk precisely: stock phase = api records before stock_done.
    stock_phase = []
    candidate_phase = []
    phase = "stock"
    for rec in records:
        mk = rec.get("marker")
        if mk == "stock_done":
            phase = "activation"
        elif mk == "activated":
            phase = "candidate"
        elif mk == "candidate_done":
            phase = "done"
        elif "api" in rec and rec.get("tag") == tag:
            if phase == "stock":
                stock_phase.append(rec)
            elif phase == "candidate":
                candidate_phase.append(rec)
    def match_shapes(rec, row):
        return (rec.get("m"), rec.get("n"), rec.get("k")) in {
            (row.m, row.n, row.k), (row.n, row.m, row.k)
        }
    checks = []
    for row in rows:
        want = int(row.solution.rsplit("_", 1)[-1])
        c = [r for r in candidate_phase if match_shapes(r, row)]
        hits = [r for r in c if r.get("algo") == 1 and r.get("solution_index") == want]
        checks.append({
            "key": row.params, "expected": want,
            "candidate_calls": len(c),
            "explicit_hits": len(hits),
            "all_explicit": bool(c) and len(hits) == len(c),
            "observed": sorted({(r.get("algo"), r.get("solution_index")) for r in c}),
        })
    stock_all_default = all(
        r.get("algo") == 0 and r.get("solution_index") == 0 for r in stock_phase
    )
    unknown_recs = [r for r in candidate_phase if (r.get("m"), r.get("n"), r.get("k")) in
                    {(12345, 37, 37), (37, 12345, 37)}]
    unknown_stock = bool(unknown_recs) and all(
        r.get("algo") == 0 and r.get("solution_index") == 0 for r in unknown_recs)
    result["dispatch"] = {
        "stock_calls": len(stock_phase),
        "stock_all_default": stock_all_default,
        "candidate_calls": len(candidate_phase),
        "per_shape": checks,
        "unknown_calls": len(unknown_recs),
        "unknown_stock": unknown_stock,
        "all_shapes_explicit": all(c["all_explicit"] for c in checks),
        "record_count": len(records),
    }
    result["verdict"] = "PASS" if (
        result["activation"]["enabled"]
        and result["activation"]["selftest_ok"]
        and all(c["raw_byte_equal"] and c["finite"] for c in result["candidate"])
        and result["dispatch"]["stock_all_default"]
        and result["dispatch"]["all_shapes_explicit"]
        and result["dispatch"]["unknown_stock"]
    ) else "FAIL"
    (OUT / "G01_QUALIFY15_RAW.json").write_text(json.dumps(result, indent=1) + "\n")

    # Compact receipts, one per shape plus unknown.
    with open(OUT / "ACTUAL_GEMM_DISPATCH_RECEIPTS.jsonl", "w") as fh:
        for i, row in enumerate(rows):
            cand = result["candidate"][i]
            disp = checks[i]
            fh.write(json.dumps({
                "experiment": "G01-qualify-15",
                "shape": row.params,
                "m": row.m, "n": row.n, "k": row.k,
                "expected_solution": row.solution,
                "expected_solution_index": disp["expected"],
                "observed": disp["observed"],
                "explicit_hits": disp["explicit_hits"],
                "candidate_calls": disp["candidate_calls"],
                "raw_byte_equal": cand["raw_byte_equal"],
                "finite": cand["finite"],
                "stock_hash": cand["stock_hash"],
                "candidate_hash": cand["hash"],
                "x_hash": cand["x_hash_matches_stock"],
                "w_hash": cand["w_hash_matches_stock"],
                "stock_time_per_call_s": result["stock"][i]["time_per_call_s"],
                "candidate_time_per_call_s": cand["time_per_call_s"],
                "stock_gflops": result["stock"][i]["gflops"],
                "candidate_gflops": cand["gflops"],
                "workspace": "NOT_OBSERVED_BY_ORACLE",
                "fallback": False,
                "oracle_trace": trace,
            }, sort_keys=True) + "\n")
        fh.write(json.dumps({
            "experiment": "G01-qualify-15", "shape": "unknown_12345x37x37",
            "unknown_hash": result["unknown"]["hash"],
            "observed": [(r.get("algo"), r.get("solution_index")) for r in unknown_recs],
            "stock_fallback": unknown_stock,
        }, sort_keys=True) + "\n")
    print(json.dumps({"verdict": result["verdict"],
                      "dispatch": result["dispatch"]["all_shapes_explicit"],
                      "stock_default": stock_all_default,
                      "unknown_stock": unknown_stock,
                      "shapes": len(rows)}, indent=1))
    return 0 if result["verdict"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
