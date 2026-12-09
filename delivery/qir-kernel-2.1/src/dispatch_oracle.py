"""Actual-dispatch evidence for Health Check physical mode.

The oracle is an LD_PRELOAD interposer for ``rocblas_gemm_ex``.  It records the
algorithm selector and ``solution_index`` that the process actually passed to
rocBLAS.  Table loading, numerical equality or timing cannot prove this.

The health check never infers a hit from the CSV or from the TunableOp result
registry.  It spawns a fresh probe process with the oracle preloaded, then
requires a post-activation qualified GEMM to carry ``algo=1`` and the exact
solution id from the CSV.  An unregistered shape in the same segment must show
``algo=0/solution_index=0`` (stock).  Missing, stale or malformed traces are
NOT_ESTABLISHED, never PASS.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_oracle() -> Path | None:
    candidates = []
    env = os.environ.get("QIR21_DISPATCH_ORACLE_SO")
    if env:
        candidates.append(Path(env))
    candidates.append(ROOT / "tools/dispatch_oracle/libqir_dispatch_oracle.so")
    candidates.append(
        ROOT.parents[1] / "bench/qir_gpu_requal/oracle/libqir_dispatch_oracle.so"
    )
    for path in candidates:
        if path.is_file() and not path.is_symlink():
            return path
    return None


def append_marker(path: Path, marker: str, **extra) -> None:
    rec = {"marker": marker, "ts_ns": time.time_ns(), **extra}
    data = (json.dumps(rec, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def parse_trace(path: Path) -> tuple[list[dict], str | None]:
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        return [], f"trace_unreadable:{exc}"
    records = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            return [], "trace_malformed_json"
    return records, None


def _expected_solution(shape: tuple[int, int, int]) -> tuple[str, str]:
    sys.path.insert(0, str(ROOT))
    from src.solution_table import parse_table

    table = parse_table(ROOT / "configs/gemm_exact_w7900_linux.csv",
                        require_terminating_newline=False)
    m, n, k = shape
    want = f"tn_{m}_{n}_{k}_ld_{k}_{k}_{m}"
    for row in table.rows:
        if row.params == want:
            return row.solution, want
    raise KeyError(want)


def probe_payload(tag: str) -> dict:
    """Runs inside the isolated probe process (no dispatch claims here)."""
    import torch

    sys.path.insert(0, str(ROOT))
    from src import gemm_dispatch
    from src.dispatch_oracle import append_marker

    log = Path(os.environ["QIR_ORACLE_LOG"])
    shape = (4096, 4096, 4096)
    unknown = (12345, 37, 37)
    want_solution, want_key = _expected_solution(shape)

    def tensor_hash(t) -> str:
        return hashlib.sha256(
            t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()

    import torch.cuda.tunable as tunable

    tunable.enable(False)
    g = torch.Generator(device="cuda").manual_seed(20261209)
    m, n, k = shape
    x = torch.randn((m, k), device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)
    w = torch.randn((n, k), device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)
    x2 = torch.randn((unknown[0], unknown[1]), device="cuda", dtype=torch.float32,
                     generator=g).to(torch.bfloat16)
    w2 = torch.randn((unknown[2], unknown[2]), device="cuda", dtype=torch.float32,
                     generator=g).to(torch.bfloat16)
    stock_q = torch.mm(x, w.t())
    stock_u = torch.mm(x2, w2.t())
    torch.cuda.synchronize()
    append_marker(log, "stock_refs_done",
                  qualified_hash=tensor_hash(stock_q),
                  unknown_hash=tensor_hash(stock_u))
    cfg = os.environ.get("QIR21_CONFIG_DIR")
    kw = {"config_dir": Path(cfg)} if cfg else {}
    selftest = os.environ.get("QIR21_PROBE_SELFTEST", "1") != "0"
    st = gemm_dispatch.enable_exact_gemm(mode="on", selftest=selftest, **kw)
    append_marker(log, "activation_done", state=st.state, enabled=bool(st.enabled),
                  reason_code=st.reason_code)
    if not st.enabled:
        return {"status": "ACTIVATION_FAILED", "gemm": st.to_dict(),
                "want": want_solution, "want_key": want_key}
    y = torch.mm(x, w.t())
    y2 = torch.mm(x2, w2.t())
    torch.cuda.synchronize()
    append_marker(log, "explicit_dispatch_done",
                  qualified_hash=tensor_hash(y), unknown_hash=tensor_hash(y2),
                  qualified_bitwise=bool(torch.equal(stock_q, y)),
                  unknown_bitwise=bool(torch.equal(stock_u, y2)))
    tb = st.selftest.get("bitwise", {})
    return {
        "status": "PROBE_COMPLETE",
        "tag": tag,
        "gemm": st.to_dict(),
        "want_solution": want_solution,
        "want_key": want_key,
        "qualified_hash": tensor_hash(y),
        "unknown_hash": tensor_hash(y2),
        "stock_qualified_hash": tensor_hash(stock_q),
        "stock_unknown_hash": tensor_hash(stock_u),
        "qualified_bitwise": bool(torch.equal(stock_q, y)),
        "unknown_bitwise": bool(torch.equal(stock_u, y2)),
        "selftest_bitwise_ok": bool(tb.get("ok", False)),
        "finite": bool(torch.isfinite(y).all().item()),
    }


def _segment(records: list[dict], start_marker: str, end_marker: str | None) -> list[dict]:
    out = []
    active = False
    for rec in records:
        if rec.get("marker") == start_marker:
            active = True
            continue
        if end_marker and rec.get("marker") == end_marker:
            active = False
            continue
        if active and "api" in rec:
            out.append(rec)
    return out


def evaluate_trace(records: list[dict], probe: dict) -> dict:
    want = probe.get("want_solution")
    try:
        want_id = int(want.rsplit("_", 1)[-1]) if want else None
    except ValueError:
        want_id = None
    result = {
        "oracle_records": len(records),
        "expected_key": probe.get("want_key"),
        "expected_solution": want,
        "expected_solution_index": want_id,
        "checks": {},
        "status": "NOT_ESTABLISHED",
    }
    if probe.get("status") != "PROBE_COMPLETE":
        result["reason"] = "probe_not_complete"
        return result
    if not records:
        result["reason"] = "trace_empty"
        return result
    if not any(r.get("marker") == "explicit_dispatch_done" for r in records):
        result["reason"] = "trace_missing_explicit_marker"
        return result
    seg = _segment(records, "activation_done", "explicit_dispatch_done")
    if not seg:
        # Some TunableOp builds log the activation selftest synchronously before
        # the activation marker; use the post-activation segment as authoritative.
        seg = _segment(records, "activation_done", None)
    if not seg:
        result["reason"] = "no_post_activation_calls"
        return result
    q = [r for r in seg if (r.get("m"), r.get("n"), r.get("k")) == (4096, 4096, 4096)]
    # rocBLAS is column-major: PyTorch row-major (M=12345,N=37,K=37)
    # appears as (m=37,n=12345,k=37) at this API boundary.
    unknown_shapes = {(12345, 37, 37), (37, 12345, 37)}
    u = [r for r in seg if (r.get("m"), r.get("n"), r.get("k")) in unknown_shapes]
    hit = [r for r in q if r.get("algo") == 1 and r.get("solution_index") == want_id]
    stock_u = [r for r in u if r.get("algo") == 0 and r.get("solution_index") == 0]
    result["checks"]["qualified_calls"] = len(q)
    result["checks"]["qualified_explicit_hits"] = len(hit)
    result["checks"]["unknown_calls"] = len(u)
    result["checks"]["unknown_stock_calls"] = len(stock_u)
    result["checks"]["qualified_all_expected"] = bool(q) and len(hit) == len(q)
    result["checks"]["unknown_all_stock"] = bool(u) and len(stock_u) == len(u)
    result["checks"]["numerical_bitwise"] = bool(
        probe.get("qualified_bitwise") and probe.get("unknown_bitwise")
        and probe.get("selftest_bitwise_ok")
    )
    result["observed_solution_indices"] = sorted(
        {r.get("solution_index") for r in q}
    )
    result["observed_algorithms"] = sorted({r.get("algo") for r in q})
    ok = (
        want_id is not None
        and result["checks"]["qualified_all_expected"]
        and result["checks"]["unknown_all_stock"]
        and result["checks"]["numerical_bitwise"]
    )
    result["status"] = "ESTABLISHED" if ok else "REJECTED"
    if not ok:
        if not q:
            result["reason"] = "qualified_shape_not_in_trace"
        elif not hit:
            result["reason"] = "explicit_solution_not_observed"
        elif not result["checks"]["unknown_all_stock"]:
            result["reason"] = "unknown_shape_not_stock"
        else:
            result["reason"] = "numerical_mismatch"
    return result


def run_physical_probe(timeout_s: float = 600.0) -> dict:
    oracle = find_oracle()
    if oracle is None:
        return {"status": "NOT_ESTABLISHED",
                "reason": "DISPATCH_ORACLE_NOT_AVAILABLE"}
    tag = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="qir21-oracle-") as tmp:
        tmpdir = Path(tmp)
        trace = tmpdir / "oracle.jsonl"
        payload_path = tmpdir / "probe.json"
        env = dict(os.environ)
        env.update({
            "LD_PRELOAD": str(oracle),
            "QIR_ORACLE_LOG": str(trace),
            "QIR_ORACLE_TAG": tag,
            "QIR21_EXACT_GEMM": "off",
        })
        cmd = [sys.executable, str(ROOT / "scripts/health_check.py"),
               "--mode", "dispatch_probe", "--out", str(payload_path)]
        ts = time.time()
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                  timeout=timeout_s, cwd=str(ROOT))
            rc = proc.returncode
            stderr_tail = proc.stderr[-4000:]
        except subprocess.TimeoutExpired as exc:
            return {"status": "FAIL", "reason": "probe_timeout",
                    "oracle": str(oracle), "oracle_sha256": sha256_file(oracle),
                    "timeout_s": timeout_s, "stderr": (exc.stderr or "")[-2000:]}
        probe = {}
        if payload_path.is_file():
            try:
                probe = json.loads(payload_path.read_text())
            except json.JSONDecodeError:
                probe = {"status": "PROBE_JSON_MALFORMED"}
        records, parse_error = parse_trace(trace)
        evaluation = evaluate_trace(records, probe)
        out = {
            "status": evaluation["status"],
            "reason": evaluation.get("reason"),
            "oracle": str(oracle),
            "oracle_sha256": sha256_file(oracle),
            "tag": tag,
            "probe_rc": rc,
            "seconds": round(time.time() - ts, 3),
            "probe": probe,
            "evaluation": evaluation,
            "trace_records": records,
            "trace_sha256": hashlib.sha256(
                trace.read_bytes()).hexdigest() if trace.exists() else None,
            "stderr_tail": stderr_tail,
        }
        if parse_error:
            out["status"] = "NOT_ESTABLISHED"
            out["reason"] = parse_error
        return out
