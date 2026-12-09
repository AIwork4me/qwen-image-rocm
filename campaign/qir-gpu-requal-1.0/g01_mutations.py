#!/usr/bin/env python3
"""G01 mutation controls: prove the evaluator rejects fake dispatch evidence."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT / "delivery/qir-kernel-2.1"
OUT = ROOT / "reports/qir-gpu-requal-1.0"
sys.path.insert(0, str(DELIVERY))

from src import dispatch_oracle  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def base_lines():
    return (DELIVERY / "configs/gemm_exact_w7900_linux.csv").read_text().splitlines()


def write_variant(dirpath: Path, lines, profile_mut=None, missing_csv=False,
                  qualified_mut=None):
    cfg = dirpath
    cfg.mkdir(parents=True, exist_ok=True)
    csv_path = cfg / "gemm_exact_w7900_linux.csv"
    if not missing_csv:
        csv_path.write_text("\n".join(lines) + "\n")
    profile = json.loads((DELIVERY / "configs/w7900_linux_qir21.json").read_text())
    if not missing_csv:
        profile["csv_sha256"] = sha256(csv_path)
        profile["csv_entries"] = sum(1 for ln in lines if ln.startswith("Gemm"))
    if profile_mut:
        profile_mut(profile)
    (cfg / "w7900_linux_qir21.json").write_text(json.dumps(profile, indent=1))
    q = json.loads((DELIVERY / "configs/qualified_shapes.json").read_text())
    if qualified_mut:
        qualified_mut(q)
    (cfg / "qualified_shapes.json").write_text(json.dumps(q, indent=1))
    return cfg


def run_variant(name: str, cfg: Path, selftest: bool = True):
    old = {k: os.environ.get(k) for k in ("QIR21_CONFIG_DIR", "QIR21_PROBE_SELFTEST")}
    os.environ["QIR21_CONFIG_DIR"] = str(cfg)
    os.environ["QIR21_PROBE_SELFTEST"] = "1" if selftest else "0"
    try:
        res = dispatch_oracle.run_physical_probe(timeout_s=300)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return {
        "variant": name,
        "status": res.get("status"),
        "reason": res.get("reason"),
        "probe_status": (res.get("probe") or {}).get("status"),
        "probe_reason": (res.get("probe") or {}).get("reason")
                        or (res.get("probe") or {}).get("error"),
        "observed_solution_indices": (res.get("evaluation") or {}).get("observed_solution_indices"),
        "observed_algorithms": (res.get("evaluation") or {}).get("observed_algorithms"),
        "checks": (res.get("evaluation") or {}).get("checks"),
        "probe_rc": res.get("probe_rc"),
        "trace_records": len(res.get("trace_records") or []),
    }


def main():
    results = []
    with tempfile.TemporaryDirectory(prefix="qir21-mutations-") as tmp:
        tmp = Path(tmp)
        lines = base_lines()
        real = write_variant(tmp / "real", lines)
        results.append(run_variant("M01_real_table", real))

        # HC08: the table loads successfully, but the target shape has no entry
        # and therefore runs stock.  This must never be reported as a hit.
        default_lines = [
            ln for ln in lines
            if not ln.startswith("GemmTunableOp_BFloat16_TN,tn_4096_4096_4096")
        ]
        def drop4096(q):
            q["shapes"].pop("4096x4096x4096", None)
        d = write_variant(tmp / "default4096", default_lines, qualified_mut=drop4096)
        results.append(run_variant("M02_table_loaded_but_stock_default", d))

        wrong_lines = [ln for ln in lines]
        for i, ln in enumerate(wrong_lines):
            if ln.startswith("GemmTunableOp_BFloat16_TN,tn_4096_4096_4096"):
                parts = ln.split(",")
                parts[2] = "Gemm_Rocblas_-1140856061"
                wrong_lines[i] = ",".join(parts)
        w = write_variant(tmp / "wrongid", wrong_lines)
        results.append(run_variant("M03_wrong_solution_id", w, selftest=False))

        badv = [ln.replace("Validator,PT_VERSION,2.10.0", "Validator,PT_VERSION,2.9.9")
                for ln in lines]
        v = write_variant(tmp / "badvalidator", badv)
        results.append(run_variant("M04_validator_mismatch", v))

        m = write_variant(tmp / "missing", lines, missing_csv=True)
        results.append(run_variant("M05_missing_csv", m))

    # Evaluator-only controls (no GPU): empty/malformed/stale/tampered evidence.
    probe = {"status": "PROBE_COMPLETE", "want_solution": "Gemm_Rocblas_-1140856068",
             "want_key": "tn_4096_4096_4096_ld_4096_4096_4096",
             "qualified_bitwise": True, "unknown_bitwise": True,
             "selftest_bitwise_ok": True}
    good_trace = [
        {"marker": "activation_done"},
        {"api": "rocblas_gemm_ex", "m": 4096, "n": 4096, "k": 4096,
         "algo": 1, "solution_index": -1140856068},
        {"api": "rocblas_gemm_ex", "m": 37, "n": 12345, "k": 37,
         "algo": 0, "solution_index": 0},
        {"marker": "explicit_dispatch_done"},
    ]
    controls = {
        "M06_empty_trace": dispatch_oracle.evaluate_trace([], probe),
        "M07_missing_explicit_marker": dispatch_oracle.evaluate_trace(
            good_trace[:-1], probe),
        "M08_numeric_mismatch": dispatch_oracle.evaluate_trace(
            good_trace, {**probe, "qualified_bitwise": False}),
        "M09_stock_instead_of_explicit": dispatch_oracle.evaluate_trace(
            [good_trace[0],
             {"api": "rocblas_gemm_ex", "m": 4096, "n": 4096, "k": 4096,
              "algo": 0, "solution_index": 0},
             good_trace[2], good_trace[3]], probe),
        "M10_unknown_shape_not_stock": dispatch_oracle.evaluate_trace(
            [good_trace[0], good_trace[1],
             {"api": "rocblas_gemm_ex", "m": 37, "n": 12345, "k": 37,
              "algo": 1, "solution_index": -1140856068},
             good_trace[3]], probe),
    }
    for k, v in controls.items():
        results.append({"variant": k, "status": v.get("status"),
                        "reason": v.get("reason"),
                        "checks": v.get("checks")})
    payload = {
        "experiment": "G01-dispatch-oracle-mutations",
        "oracle_sha256": sha256(DELIVERY / "tools/dispatch_oracle/libqir_dispatch_oracle.so"),
        "results": results,
        "accepted": results[0]["status"] == "ESTABLISHED",
        "rejected_controls": [r["variant"] for r in results[1:]
                              if r.get("status") != "ESTABLISHED"],
        "unexpected_passes": [r["variant"] for r in results[1:]
                              if r.get("status") == "ESTABLISHED"],
    }
    (OUT / "DISPATCH_ORACLE_MUTATION_RESULTS.json").write_text(
        json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: payload[k] for k in (
        "accepted", "rejected_controls", "unexpected_passes")}, indent=1))
    for r in results:
        print(r["variant"], r["status"], r.get("reason") or r.get("probe_reason") or "")


if __name__ == "__main__":
    main()
