#!/usr/bin/env python3
"""Collect the CPU-stage acceptance runs into evidence JSON files.

This script *executes* the commands it records; nothing is transcribed by hand.
It writes:

* ``evidence/R01_QUALIFY_CLI.json``  -- qualify / activation / preflight runs
* ``evidence/R01_HEALTH_CHECK.json`` -- layered health run

It never claims a GPU/Linux qualification; every payload keeps
``linux_gpu_qualified: false``.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
MAX_CAPTURE = 6000


def _timestamp() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def run(argv: list[str]) -> tuple[dict, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, *argv], capture_output=True, text=True,
        cwd=str(ROOT), env=env, timeout=600,
    )
    entry = {
        "argv": argv,
        "command": "python " + " ".join(argv),
        "exit_code": completed.returncode,
        "stdout": completed.stdout[:MAX_CAPTURE],
        "stdout_truncated": len(completed.stdout) > MAX_CAPTURE,
        "stderr": completed.stderr[:2000],
    }
    return entry, completed.stdout


def parse_payload(text: str) -> dict | None:
    start = text.find("{")
    if start < 0:
        return None
    try:
        return json.loads(text[start:])
    except json.JSONDecodeError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect CPU-stage acceptance evidence")
    parser.add_argument("--manifest", default=None,
                        help="verify this manifest in the health run")
    parser.add_argument("--state-dir", default=str(ROOT.parents[1] / ".r01-state"))
    args = parser.parse_args()

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    stamp = _timestamp()

    # Run the health check *before* rewriting any evidence file, so the manifest
    # it verifies still describes the tree that was recorded.
    health_argv = ["scripts/health_check.py",
                   "--solutions", "configs/gemm_solutions.csv"]
    if args.manifest:
        health_argv += ["--manifest", args.manifest]
    health_entry, health_stdout = run(health_argv)
    health_payload = parse_payload(health_stdout)
    layer_status = {}
    if health_payload:
        layer_status = {key: value for key, value in health_payload.items()
                        if key != "detail"}

    qualify_cases = [
        ("qualify_help", ["-m", "qir_xtx.qualify", "--help"]),
        ("qualify_unknown_profile", ["-m", "qir_xtx.qualify", "--profile", "x"]),
        ("qualify_known_profile_not_admitted",
         ["-m", "qir_xtx.qualify", "--profile", "PERFORMANCE"]),
        ("qualify_cpu_device_refused", ["-m", "qir_xtx.qualify", "--device", "cpu"]),
    ]
    qualify_runs = []
    for case_id, argv in qualify_cases:
        entry, _ = run(argv)
        entry["id"] = case_id
        qualify_runs.append(entry)

    activation_cases = [
        ("activate_without_admitted_solution",
         ["scripts/activate_profile.py", "--profile", "PERFORMANCE", "--enable",
          "--solutions", "configs/gemm_solutions.csv", "--state-dir", str(state_dir)]),
        ("rollback", ["scripts/activate_profile.py", "--rollback",
                      "--state-dir", str(state_dir)]),
        ("status", ["scripts/activate_profile.py", "--status",
                    "--state-dir", str(state_dir)]),
    ]
    activation_runs = []
    for case_id, argv in activation_cases:
        entry, _ = run(argv)
        entry["id"] = case_id
        activation_runs.append(entry)

    preflight, _ = run(["scripts/preflight.py", "--json"])

    qualify_document = {
        "schema": "qir-xtx-r01-cpu-cli-evidence/1",
        "generated_at": stamp,
        "package_root": str(ROOT),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "gpu_linux_qualification_performed": False,
        "note": ("Commands were executed on the Windows development host. The host has an "
                 "RX 7900 XTX, but no admitted profile and no established SDK identity; "
                 "no Linux GPU qualification is claimed."),
        "qualify_runs": qualify_runs,
        "activation_runs": activation_runs,
        "preflight": preflight,
        "exit_codes": {entry["id"]: entry["exit_code"]
                       for entry in qualify_runs + activation_runs}
                       | {"preflight": preflight["exit_code"]},
    }
    (EVIDENCE / "R01_QUALIFY_CLI.json").write_text(
        json.dumps(qualify_document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    health_document = {
        "schema": "qir-xtx-r01-health-evidence/1",
        "generated_at": stamp,
        "package_root": str(ROOT),
        "gpu_linux_qualification_performed": False,
        "health_run": health_entry,
        "layer_status": layer_status,
        "numerical_pass_implies_dispatch_pass": (
            (health_payload or {}).get("detail", {}).get(
                "numerical_pass_implies_dispatch_pass")),
        "product_admission": (health_payload or {}).get("detail", {}).get(
            "product_admission"),
        "memory_verdict": (health_payload or {}).get("detail", {}).get(
            "memory", {}).get("verdict"),
    }
    (EVIDENCE / "R01_HEALTH_CHECK.json").write_text(
        json.dumps(health_document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({
        "qualify_exit_codes": qualify_document["exit_codes"],
        "health_exit_code": health_entry["exit_code"],
        "layer_status": layer_status,
        "memory_verdict": health_document["memory_verdict"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
