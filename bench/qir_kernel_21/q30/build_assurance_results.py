#!/usr/bin/env python3
"""Generate CPU-side QIR-CLOSURE-2.2 assurance receipts from real executions.

This script runs the host descriptor test, the evaluator mutation/fault matrix,
the safe-runner failure injection matrix, and an install/rollback regression in
temporary directories.  It writes JSON/CSV receipts; it never claims GPU work.
"""

# ruff: noqa: E501

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
Q30 = REPO / "bench" / "qir_kernel_21" / "q30"
OUT = REPO / "reports" / "qir-closure-2.2"
DELIVERY = REPO / "delivery" / "qir-kernel-2.1"

sys.path.insert(0, str(Q30))
import numerical_evaluator as ne  # noqa: E402
import q30_descriptor as qd  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(cmd: list[str], timeout: int = 120, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False)


def descriptor_matrix() -> tuple[list[dict], dict]:
    cases = [
        ("valid_tn", qd.ProblemSpec(128, 256, 64, qd.Layout.TN, 32 << 20), "OK"),
        ("valid_nn", qd.ProblemSpec(128, 256, 64, qd.Layout.NN, 32 << 20), "OK"),
        ("zero_M", qd.ProblemSpec(0, 256, 64), "NON_POSITIVE_DIM"),
        ("negative_K", qd.ProblemSpec(128, 256, -1), "NON_POSITIVE_DIM"),
        ("M_above_int32", qd.ProblemSpec(2**31, 256, 64), "DIM_TOO_LARGE"),
        ("workspace_negative", qd.ProblemSpec(128, 256, 64, workspace_bytes=-1), "WORKSPACE_NEGATIVE"),
        ("workspace_above_cap", qd.ProblemSpec(128, 256, 64, workspace_bytes=(2 << 30) + 1), "WORKSPACE_TOO_LARGE"),
        ("fp16_dtype", qd.ProblemSpec(128, 256, 64, dtype="fp16"), "UNSUPPORTED_DTYPE"),
        ("short_output_capacity", qd.ProblemSpec(6912, 24576, 4096, c_capacity=6912), "OUTPUT_STRIDE_EXCEEDS_CAPACITY"),
        ("short_a_capacity", qd.ProblemSpec(17, 13, 11, a_capacity=142), "INPUT_STRIDE_EXCEEDS_CAPACITY"),
    ]
    rows = []
    for name, spec, expected in cases:
        d = qd.derive(spec)
        actual = d.code.value if not d.ok else "OK"
        rows.append(
            {
                "case": name,
                "expected": expected,
                "actual": actual,
                "detected": actual == expected,
                "layer": "python_descriptor_mirror",
            }
        )

    # Real file length mutations against the Python validator.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        d = qd.derive(qd.ProblemSpec(128, 256, 64, qd.Layout.TN, 32 << 20))
        for name, n in (("a.bin", d.b_bytes), ("b.bin", d.a_bytes), ("ref.bin", d.c_bytes)):
            (root / name).write_bytes(b"\0" * n)
        for name in ("a.bin", "b.bin", "ref.bin"):
            p = root / name
            old = p.read_bytes()
            p.write_bytes(old[:-2])
            _, errors = qd.validate_case(
                mode="tn", M=128, N=256, K=64, workspace_mb=32,
                a_path=str(root / "a.bin"), b_path=str(root / "b.bin"),
                ref_path=str(root / "ref.bin"), check_files=True,
            )
            actual = errors[0]["code"] if errors else "OK"
            rows.append(
                {
                    "case": f"short_{name}",
                    "expected": "FILE_SIZE_MISMATCH",
                    "actual": actual,
                    "detected": actual == "FILE_SIZE_MISMATCH",
                    "layer": "python_file_length",
                }
            )
            p.write_bytes(old)
    detected = sum(1 for r in rows if r["detected"])
    summary = {"total": len(rows), "detected": detected, "all_detected": detected == len(rows)}
    return rows, summary


def cpp_host_test() -> dict:
    gpp = shutil.which("g++")
    if not gpp:
        return {"status": "NOT_RUN", "reason": "g++ missing"}
    with tempfile.TemporaryDirectory() as td:
        binary = Path(td) / "test_gemm_descriptor"
        cp = run(
            [gpp, "-std=c++17", "-O2", "-Wall", "-Wextra", f"-I{Q30}",
             str(Q30 / "tests" / "test_gemm_descriptor.cpp"), "-o", str(binary)],
            timeout=120,
        )
        if cp.returncode != 0:
            return {"status": "COMPILE_FAILED", "stderr": cp.stderr[-4000:]}
        rr = run([str(binary)], timeout=60)
        return {
            "status": "PASS" if rr.returncode == 0 else "FAIL",
            "stdout": rr.stdout.strip(),
            "returncode": rr.returncode,
        }


def evaluator_results() -> tuple[dict, list[dict]]:
    results = {name: fn().to_dict() for name, fn in ne.mutation_cases()}
    for fault in ("alloc", "init", "launch", "sync", "readback", "partial_readback"):
        results[f"fault_{fault}"] = ne.compare_raw_bytes(
            b"\0\0", b"\0\0", expected_element_count=1, fault=fault
        ).to_dict()
    rows = []
    for name, r in results.items():
        rows.append(
            {
                "mutation": name,
                "execution_status": r["execution_status"],
                "exact_allowed": r["exact_allowed"],
                "different_elements": r["different_element_count"],
                "error_code": r["error_code"],
                "expected": (
                    "EXACT_REJECTED" if name == "nonfinite_identity_rejected" else
                    "EXACT_ALLOWED" if name == "identical_bytes" else
                    "NOT_EXACT"
                ),
                "detected": (
                    not r["exact_allowed"]
                    if name != "identical_bytes"
                    else r["exact_allowed"]
                ),
            }
        )
    write_json(OUT / "EVALUATOR_MUTATION_RESULTS.json", results)
    write_csv(OUT / "EVALUATOR_FAILURE_STATE_MATRIX.csv", rows)
    false_exact = sum(1 for n, r in results.items() if n != "identical_bytes" and r["exact_allowed"])
    summary = {
        "cases": len(results),
        "false_exact": false_exact,
        "fail_closed": false_exact == 0,
        "faults_return_failed_status": all(
            results[f"fault_{f}"]["execution_status"] == "COMPARISON_EXECUTION_FAILED"
            for f in ("alloc", "init", "launch", "sync", "readback", "partial_readback")
        ),
    }
    return summary, rows


def make_case(root: Path) -> dict:
    d = qd.derive(qd.ProblemSpec(128, 256, 64, qd.Layout.TN, 32 << 20))
    root.mkdir(parents=True, exist_ok=True)
    (root / "a.bin").write_bytes(b"\1\0" * d.b_elements)
    (root / "b.bin").write_bytes(b"\2\0" * d.a_elements)
    (root / "ref.bin").write_bytes(b"\3\0" * d.c_elements)
    meta = {
        "M": 128, "N": 256, "K": 64, "layout": "tn",
        "files": {n: sha(root / n) for n in ("a.bin", "b.bin", "ref.bin")},
    }
    (root / "meta.json").write_text(json.dumps(meta))
    return meta


def fake_harness(path: Path, behavior: str) -> None:
    script = f'''#!/usr/bin/env python3
import json, sys, time
from pathlib import Path
args = sys.argv[1:]
def val(flag, default=None):
    return args[args.index(flag)+1] if flag in args else default
if "--preflight" in args:
    print("PREFLIGHT mode=tn M=128 N=256 K=64 OK")
    sys.exit(0)
behavior = {behavior!r}
if behavior == "timeout":
    time.sleep(30)
if behavior == "fail":
    print("GPU_RUNTIME_FAIL code=INJECTED", file=sys.stderr)
    sys.exit(4)
out = Path(val("--out"))
out.parent.mkdir(parents=True, exist_ok=True)
if behavior == "no_result":
    sys.exit(0)
if behavior == "bad_json":
    out.write_text("{{not json")
    sys.exit(0)
schema = {{
 "schema_version": 2, "mode": "tn", "M": 128, "N": 256, "K": 64,
 "descriptor": {{"lda":64,"ldb":64,"ldc":256,"a_bytes":32768,"b_bytes":16384,"c_bytes":65536}},
 "timing_boundary": "test",
 "stock": {{"ran":True,"bitwise_vs_ref":True,"compare_ok":True,"median_ms":0.01}},
 "bench_arms": [{{"name":"stock","valid":True,"executed":True,"synchronized":True,"median_ms":0.01,"timing_scope":"kernel_only"}}],
}}
if behavior == "missing_schema":
    del schema["stock"]
if behavior == "stock_failed":
    schema["stock"]["compare_ok"] = False
out.write_text(json.dumps(schema))
'''
    path.write_text(script)
    path.chmod(0o755)


def safe_runner_matrix() -> tuple[list[dict], dict]:
    rows = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        case = root / "case"
        make_case(case)
        runs = root / "runs"
        runner = Q30 / "q30_safe_runner.py"
        behaviors = [
            ("complete", "HARNESS_FAILED_OR_COMPLETE", None),
            ("fail", "HARNESS_FAILED", None),
            ("timeout", "HARNESS_TIMEOUT", None),
            ("no_result", "RESULT_MISSING", None),
            ("bad_json", "RESULT_INVALID_JSON", None),
            ("missing_schema", "RESULT_SCHEMA_INVALID", None),
            ("stock_failed", "STOCK_COMPARATOR_OR_GEMM_FAILED", None),
        ]
        for behavior, expected, _ in behaviors:
            harness = root / f"harness_{behavior}.py"
            fake_harness(harness, behavior)
            exp_id = f"inj-{behavior}"
            cmd = [
                sys.executable, str(runner),
                "--experiment-id", exp_id,
                "--mode", "tn", "--M", "128", "--N", "256", "--K", "64",
                "--workspace-mb", "32",
                "--case-dir", str(case),
                "--harness", str(harness),
                "--out-dir", str(runs),
                "--max-hipblaslt", "1", "--warmup", "1", "--iters", "1",
                "--timeout-s", "2" if behavior == "timeout" else "30",
            ]
            cp = run(cmd, timeout=60)
            actual = "COMPLETE" if cp.returncode == 0 else "UNKNOWN"
            if behavior == "complete" and cp.returncode == 0:
                actual = "COMPLETE"
            elif cp.returncode != 0:
                failure = runs / exp_id / "FAILURE.json"
                if failure.exists():
                    actual = json.loads(failure.read_text())["code"]
            detected = (
                actual == "COMPLETE" if behavior == "complete" else actual == expected
            )
            rows.append(
                {
                    "case": behavior,
                    "expected": "COMPLETE" if behavior == "complete" else expected,
                    "actual": actual,
                    "detected": detected,
                    "exit_code": cp.returncode,
                }
            )
        # tampered input
        (case / "a.bin").write_bytes(b"\xff" * 4)
        tampered = root / "harness_complete.py"
        fake_harness(tampered, "complete")
        cp = run(
            [sys.executable, str(runner), "--experiment-id", "inj-tampered",
             "--mode", "tn", "--M", "128", "--N", "256", "--K", "64",
             "--workspace-mb", "32", "--case-dir", str(case),
             "--harness", str(tampered), "--out-dir", str(runs), "--preflight-only"],
            timeout=60,
        )
        failure = runs / "inj-tampered" / "FAILURE.json"
        actual = json.loads(failure.read_text())["code"] if failure.exists() else "UNKNOWN"
        rows.append(
            {
                "case": "tampered_input",
                "expected": "INPUT_VERIFICATION_FAILED",
                "actual": actual,
                "detected": actual == "INPUT_VERIFICATION_FAILED",
                "exit_code": cp.returncode,
            }
        )
    write_csv(OUT / "BENCHMARK_FAILURE_INJECTION_MATRIX.csv", rows)
    detected = sum(1 for r in rows if r["detected"])
    return rows, {"total": len(rows), "detected": detected, "all_detected": detected == len(rows)}


def install_rollback() -> dict:
    # Ensure manifest reflects the current package before installation.
    run([sys.executable, str(DELIVERY / "scripts" / "build_manifest.py")], timeout=120)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        comfy = root / "comfy"
        (comfy / "custom_nodes").mkdir(parents=True)
        dest = root / "pkg"
        env = dict(os.environ)
        env.update(
            {
                "QIR21_INSTALL_DIR": str(dest),
                "QIR21_CPU_ONLY": "1",
                "QIR21_PYTHON": sys.executable,
            }
        )
        steps = {}

        def step(name: str, cmd: list[str]):
            cp = run(cmd, timeout=180, env=env)
            steps[name] = {"rc": cp.returncode, "stdout": cp.stdout[-2000:], "stderr": cp.stderr[-2000:]}
            return cp.returncode

        steps["install_rc"] = step(
            "install", ["bash", str(DELIVERY / "scripts" / "install.sh"), str(comfy)]
        )
        steps["link_exists"] = (comfy / "custom_nodes" / "qir21_dispatch").exists()
        steps["default_off_health_rc"] = step(
            "health_off", [sys.executable, str(dest / "scripts" / "health_check.py"), "--mode", "off", "--out", str(root / "health_off.json")]
        )
        steps["package_health_rc"] = step(
            "health_package", [sys.executable, str(dest / "scripts" / "health_check.py"), "--mode", "package", "--out", str(root / "health_package.json")]
        )
        steps["second_install_rc"] = step(
            "install_again", ["bash", str(DELIVERY / "scripts" / "install.sh"), str(comfy)]
        )
        (comfy / "custom_nodes" / "qir20_exact_gemm").mkdir()
        steps["legacy_conflict_rc"] = step(
            "install_legacy", ["bash", str(DELIVERY / "scripts" / "install.sh"), str(comfy)]
        )
        env_allow = dict(env)
        env_allow["QIR21_ALLOW_LEGACY_COEXIST"] = "1"
        cp = run(["bash", str(DELIVERY / "scripts" / "install.sh"), str(comfy)], timeout=180, env=env_allow)
        steps["legacy_allow_rc"] = cp.returncode
        shutil.rmtree(comfy / "custom_nodes" / "qir20_exact_gemm")
        (dest / "USER_NOTES.txt").write_text("user data\n")
        steps["third_install_rc"] = step(
            "install_third", ["bash", str(DELIVERY / "scripts" / "install.sh"), str(comfy)]
        )
        steps["user_file_preserved_before_rollback"] = (dest / "USER_NOTES.txt").exists()
        steps["rollback_rc"] = step(
            "rollback", ["bash", str(DELIVERY / "scripts" / "rollback.sh"), str(comfy)]
        )
        steps["link_removed_after_rollback"] = not (comfy / "custom_nodes" / "qir21_dispatch").exists()
        steps["user_file_preserved_after_rollback"] = (dest / "USER_NOTES.txt").exists()
        steps["backup_dir_present"] = any(dest.glob(".qir21_backup.*"))
        passed = (
            steps["install_rc"] == 0
            and steps["link_exists"]
            and steps["default_off_health_rc"] == 0
            and steps["package_health_rc"] == 0
            and steps["second_install_rc"] == 0
            and steps["legacy_conflict_rc"] == 6
            and steps["legacy_allow_rc"] == 0
            and steps["third_install_rc"] == 0
            and steps["user_file_preserved_before_rollback"]
            and steps["rollback_rc"] == 0
            and steps["link_removed_after_rollback"]
            and steps["user_file_preserved_after_rollback"]
        )
        receipt = {
            "scope": "CPU_ONLY_PACKAGE_AND_LINK_TEST",
            "gpu_claim": "NONE",
            "historical_gpu_install_status": "HISTORICAL_VALIDATED_SEPARATELY",
            "cpu_regression_result": "PASS" if passed else "FAIL",
            "steps": steps,
        }
        write_json(OUT / "INSTALL_ROLLBACK_REGRESSION_RESULTS.json", receipt)
        return receipt


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, desc_summary = descriptor_matrix()
    cpp = cpp_host_test()
    rows.append(
        {
            "case": "cpp_descriptor_host_tests",
            "expected": "PASS",
            "actual": cpp["status"],
            "detected": cpp["status"] == "PASS",
            "layer": "cpp_host",
        }
    )
    write_csv(OUT / "HARNESS_SAFETY_TEST_MATRIX.csv", rows)
    eval_summary, _ = evaluator_results()
    runner_rows, runner_summary = safe_runner_matrix()
    install = install_rollback()
    summary = {
        "descriptor": desc_summary,
        "cpp_descriptor_host": cpp,
        "evaluator": eval_summary,
        "safe_runner": runner_summary,
        "install_rollback_cpu": install["cpu_regression_result"],
    }
    write_json(OUT / "ASSURANCE_BUILD_SUMMARY.json", summary)
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0 if all(
        [desc_summary["all_detected"], cpp["status"] == "PASS", eval_summary["fail_closed"],
         runner_summary["all_detected"], install["cpu_regression_result"] == "PASS"]
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
