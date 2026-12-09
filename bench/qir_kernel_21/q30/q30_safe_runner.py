#!/usr/bin/env python3
"""Q30 safe runner: the only supported entry point for a corrected GPU run.

Guarantees:
  * never invokes the legacy hipblaslt_exact harness;
  * runs descriptor preflight before any GPU allocation;
  * verifies input/reference SHA256 from meta.json;
  * checks the harness exit code and validates the result schema;
  * writes results atomically and never overwrites a completed experiment;
  * supports bounded runtime, resume, experiment IDs and an optional worker
    pidfile that is stopped on failure.

A preflight-only run is CPU-side and does not touch the GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

Q30 = Path(__file__).resolve().parent
REPO = Q30.parents[2]
DEFAULT_HARNESS = Q30 / "cross_library"
DEFAULT_OUT = REPO / "bench" / "results" / "qir-closure-2.2"
PREP = Q30 / "prep_case.py"

sys.path.insert(0, str(Q30))
import q30_descriptor  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def stop_worker(pidfile: str | None) -> str | None:
    if not pidfile:
        return None
    p = Path(pidfile)
    try:
        pid = int(p.read_text().strip())
    except (OSError, ValueError):
        return "WORKER_PIDFILE_UNREADABLE"
    try:
        os.kill(pid, signal.SIGTERM)
        return f"WORKER_STOPPED:{pid}"
    except ProcessLookupError:
        return f"WORKER_ALREADY_EXITED:{pid}"
    except OSError as exc:
        return f"WORKER_STOP_FAILED:{exc}"


def load_meta(case_dir: Path, require: bool) -> tuple[dict | None, list[str]]:
    errors: list[str] = []
    p = case_dir / "meta.json"
    if not p.exists():
        if require:
            errors.append("MISSING_META: meta.json is required to verify input hashes")
        return None, errors
    try:
        meta = json.loads(p.read_text())
    except json.JSONDecodeError as exc:
        return None, [f"BAD_META:{exc}"]
    return meta, errors


def verify_files(case_dir: Path, meta: dict, spec: q30_descriptor.Descriptor) -> list[str]:
    errors: list[str] = []
    files = meta.get("files") or {}
    expected = {
        "a.bin": spec.b_bytes,
        "b.bin": spec.a_bytes,
        "ref.bin": spec.c_bytes,
    }
    for name, want_bytes in expected.items():
        path = case_dir / name
        if not path.exists():
            errors.append(f"MISSING_INPUT:{name}")
            continue
        if path.stat().st_size != want_bytes:
            errors.append(
                f"INPUT_LENGTH:{name}: got={path.stat().st_size} expected={want_bytes}"
            )
        got = sha256_file(path)
        want = files.get(name)
        if not want:
            errors.append(f"UNHASHED_INPUT:{name}")
        elif got != want:
            errors.append(f"INPUT_HASH_MISMATCH:{name}")
    return errors


def result_schema_errors(data: dict, spec: q30_descriptor.Descriptor) -> list[str]:
    errors: list[str] = []
    required = ["schema_version", "mode", "M", "N", "K", "descriptor", "stock", "bench_arms"]
    for key in required:
        if key not in data:
            errors.append(f"SCHEMA_MISSING:{key}")
    if errors:
        return errors
    if int(data.get("M")) != spec.M or int(data.get("N")) != spec.N or int(data.get("K")) != spec.K:
        errors.append("SCHEMA_SHAPE_MISMATCH")
    if data.get("mode") != spec.layout.value:
        errors.append("SCHEMA_MODE_MISMATCH")
    stock = data.get("stock") or {}
    for key in ("ran", "bitwise_vs_ref", "compare_ok", "median_ms"):
        if key not in stock:
            errors.append(f"SCHEMA_STOCK_MISSING:{key}")
    arms = data.get("bench_arms")
    if not isinstance(arms, list):
        errors.append("SCHEMA_ARMS_NOT_LIST")
        return errors
    for i, arm in enumerate(arms):
        for key in ("name", "valid", "executed", "synchronized", "median_ms", "timing_scope"):
            if key not in arm:
                errors.append(f"SCHEMA_ARM_{i}_MISSING:{key}")
        if arm.get("valid") and not (arm.get("median_ms", 0) > 0):
            errors.append(f"SCHEMA_ARM_{i}_INVALID_LATENCY")
    return errors


def run_cmd(cmd: list[str], timeout_s: int) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", default=os.environ.get("Q30_HARNESS", str(DEFAULT_HARNESS)))
    ap.add_argument("--experiment-id", required=True)
    ap.add_argument("--mode", choices=["tn", "nn"], required=True)
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--workspace-mb", type=int, default=512)
    ap.add_argument("--max-hipblaslt", type=int, default=16)
    ap.add_argument("--do-rocblas", choices=["0", "1"], default="0")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--case-dir", default="")
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--weight-key", default="")
    ap.add_argument("--activation", default="random")
    ap.add_argument("--weights", default="")
    ap.add_argument("--random-weight", action="store_true")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--timeout-s", type=int, default=900)
    ap.add_argument("--worker-pidfile", default=os.environ.get("QIR30_WORKER_PIDFILE", ""))
    ap.add_argument("--allow-unhashed-inputs", action="store_true")
    args = ap.parse_args()

    harness = Path(args.harness)
    out_dir = Path(args.out_dir) / args.experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"M{args.M}_N{args.N}_K{args.K}_{args.mode}.json"
    manifest_path = out_dir / "RUN_MANIFEST.json"
    started = time.time()

    def fail(code: str, message: str, extra: dict | None = None) -> int:
        payload = {
            "experiment_id": args.experiment_id,
            "runner_status": "FAILED",
            "code": code,
            "message": message,
            "harness": str(harness),
            "shape": {"M": args.M, "N": args.N, "K": args.K, "mode": args.mode},
            "started_unix": started,
            "finished_unix": time.time(),
            "worker": stop_worker(args.worker_pidfile),
        }
        if extra:
            payload.update(extra)
        atomic_write(out_dir / "FAILURE.json", json.dumps(payload, indent=1, sort_keys=True) + "\n")
        print(json.dumps(payload, indent=1, sort_keys=True))
        return 2

    spec, errors = q30_descriptor.validate_case(
        mode=args.mode,
        M=args.M,
        N=args.N,
        K=args.K,
        workspace_mb=args.workspace_mb,
    )
    if not spec.ok or errors:
        return fail("DESCRIPTOR_REJECT", json.dumps(errors or [spec.message]))

    if not args.case_dir and not args.prep:
        return fail("MISSING_CASE", "provide --case-dir or --prep to create hashed inputs")
    case_dir = Path(args.case_dir) if args.case_dir else out_dir / "case"
    if args.prep:
        if not PREP.exists():
            return fail("PREP_MISSING", str(PREP))
        if not args.weight_key and not args.random_weight:
            return fail("MISSING_WEIGHT_KEY", "--weight-key is required for real weights")
        gen = [
            sys.executable,
            str(PREP),
            "--M", str(args.M),
            "--N", str(args.N),
            "--K", str(args.K),
            "--weight-key", args.weight_key or "random",
            "--layout", args.mode,
            "--activation", args.activation,
            "--seed", str(args.seed),
            "--out", str(case_dir),
        ]
        if args.weights:
            gen += ["--weights", args.weights]
        if args.random_weight:
            gen += ["--random-weight"]
        try:
            cp = run_cmd(gen, args.timeout_s)
        except subprocess.TimeoutExpired:
            return fail("PREP_TIMEOUT", f"{args.timeout_s}s")
        if cp.returncode != 0:
            return fail("PREP_FAILED", (cp.stderr or cp.stdout)[-4000:])
    else:
        case_dir = Path(args.case_dir)

    meta, meta_errors = load_meta(case_dir, require=not args.allow_unhashed_inputs)
    if meta_errors:
        return fail("META_INVALID", "; ".join(meta_errors))
    if meta is not None:
        input_errors = verify_files(case_dir, meta, spec)
        if input_errors:
            return fail("INPUT_VERIFICATION_FAILED", "; ".join(input_errors))

    if harness.exists():
        preflight_cmd = [
            str(harness), "--preflight", "--mode", args.mode,
            "--M", str(args.M), "--N", str(args.N), "--K", str(args.K),
            "--workspace-mb", str(args.workspace_mb),
        ]
        try:
            pf = run_cmd(preflight_cmd, min(args.timeout_s, 120))
        except subprocess.TimeoutExpired:
            return fail("PREFLIGHT_TIMEOUT", "harness --preflight exceeded 120s")
        if pf.returncode != 0 or "PREFLIGHT_REJECT" in (pf.stdout + pf.stderr):
            return fail("PREFLIGHT_REJECT", (pf.stdout + pf.stderr)[-4000:])
    elif not args.preflight_only:
        return fail("HARNESS_MISSING", f"{harness} does not exist")

    if result_path.exists() and not args.resume:
        return fail("RESULT_EXISTS", f"{result_path} already exists; use a new experiment id")
    if result_path.exists() and args.resume:
        try:
            old = json.loads(result_path.read_text())
        except json.JSONDecodeError:
            old = None
        if old and not result_schema_errors(old, spec):
            print(json.dumps({"runner_status": "ALREADY_COMPLETE", "result": str(result_path)}))
            return 0

    if args.preflight_only:
        payload = {
            "experiment_id": args.experiment_id,
            "runner_status": "PREFLIGHT_OK",
            "gpu_dispatched": False,
            "descriptor": spec.to_dict(),
            "inputs_verified": meta is not None,
            "input_meta": meta,
            "elapsed_s": round(time.time() - started, 3),
        }
        atomic_write(
            out_dir / "PREFLIGHT.json", json.dumps(payload, indent=1, sort_keys=True) + "\n"
        )
        print(json.dumps(payload, indent=1, sort_keys=True))
        return 0

    run_cmd_full = [
        str(harness), "--mode", args.mode,
        "--a", str(case_dir / "a.bin"),
        "--b", str(case_dir / "b.bin"),
        "--ref", str(case_dir / "ref.bin"),
        "--out", str(result_path),
        "--M", str(args.M), "--N", str(args.N), "--K", str(args.K),
        "--workspace-mb", str(args.workspace_mb),
        "--max-hipblaslt", str(args.max_hipblaslt),
        "--do-rocblas", args.do_rocblas,
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
    ]
    tmp_result = result_path.with_name(result_path.name + f".tmp.{os.getpid()}")
    run_cmd_full[run_cmd_full.index("--out") + 1] = str(tmp_result)
    try:
        cp = run_cmd(run_cmd_full, args.timeout_s)
    except subprocess.TimeoutExpired:
        return fail("HARNESS_TIMEOUT", f"{args.timeout_s}s")
    if cp.returncode != 0:
        return fail(
            "HARNESS_FAILED",
            (cp.stderr or cp.stdout)[-4000:],
            {"returncode": cp.returncode},
        )
    if not tmp_result.exists():
        return fail("RESULT_MISSING", "harness returned 0 but wrote no result")
    try:
        data = json.loads(tmp_result.read_text())
    except json.JSONDecodeError as exc:
        return fail("RESULT_INVALID_JSON", str(exc))
    schema_errors = result_schema_errors(data, spec)
    if schema_errors:
        return fail("RESULT_SCHEMA_INVALID", "; ".join(schema_errors))
    if not data["stock"].get("compare_ok") or not data["stock"].get("ran"):
        return fail("STOCK_COMPARATOR_OR_GEMM_FAILED", "stock arm is not trustworthy")
    os.replace(tmp_result, result_path)
    manifest = {
        "experiment_id": args.experiment_id,
        "runner_status": "COMPLETE",
        "gpu_dispatched": True,
        "harness": str(harness),
        "harness_sha256": sha256_file(harness) if harness.exists() else None,
        "shape": {"M": args.M, "N": args.N, "K": args.K, "mode": args.mode},
        "case_dir": str(case_dir),
        "result": str(result_path),
        "result_sha256": sha256_file(result_path),
        "input_meta": meta,
        "args": vars(args),
        "started_unix": started,
        "finished_unix": time.time(),
    }
    atomic_write(manifest_path, json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"runner_status": "COMPLETE", "result": str(result_path)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
