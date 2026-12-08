"""CPU-safe asset checks for the QIR-KERNEL-2.1 delivery package."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

DELIVERY = Path(__file__).resolve().parents[1] / "delivery" / "qir-kernel-2.1"
TABLE_SHA = "f7386f47bd2f318ff4536507d4751420d7ec9c9ac60f5c409dcb9124ae0e4afb"


def _load_solution_table():
    path = DELIVERY / "src" / "solution_table.py"
    ns: dict = {}
    exec(compile(path.read_text(), str(path), "exec"), ns)
    return type("M", (), ns)


def test_table_hash_and_entries():
    prof = json.loads((DELIVERY / "configs" / "w7900_linux_qir21.json").read_text())
    st = _load_solution_table()
    t = st.parse_table(
        DELIVERY / "configs" / "gemm_exact_w7900_linux.csv",
        expected_sha256=TABLE_SHA,
        expected_validators=prof["csv_validators"],
        expected_entries=15,
    )
    assert t.ok, t.errors
    assert prof["csv_sha256"] == TABLE_SHA


def test_defaults_off_and_no_auto():
    prof = json.loads((DELIVERY / "configs" / "w7900_linux_qir21.json").read_text())
    assert prof["auto_enable_allowed"] is False
    rx = json.loads((DELIVERY / "configs" / "rx7900xtx_linux_pending.json").read_text())
    assert rx["product_status"] == "TARGET_HARDWARE_PENDING"


def test_required_scripts_and_docs_exist():
    for rel in (
        "scripts/install.sh",
        "scripts/rollback.sh",
        "scripts/health_check.py",
        "scripts/reproduce.sh",
        "scripts/benchmark_abcd.sh",
        "scripts/qualify_w7900_linux.sh",
        "scripts/qualify_rx7900xtx_linux.sh",
        "00_README_CN.md",
        "03_PRODUCTION_INTEGRATION_CN.md",
        "07_F0_INTEGRATION_GUIDE_CN.md",
        "08_RX7900XTX_QUALIFICATION_CN.md",
        "09_TROUBLESHOOTING_ROLLBACK_CN.md",
        "F0_INTEGRATION_CONTRACT.md",
        "TARGET_QUALIFICATION_PLAN.md",
    ):
        assert (DELIVERY / rel).exists(), rel


def test_product_gate_is_not_admitted():
    gate = json.loads((DELIVERY / "PRODUCT_GATE_VERDICT.json").read_text())
    assert gate["production_admission"] == "PRODUCT_ADMISSION_NOT_ESTABLISHED"
    assert gate["production_default_changed"] is False
    assert gate["rx7900xtx"] == "TARGET_HARDWARE_PENDING"


def test_delivery_cpu_suite_runs_in_isolated_process():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(DELIVERY)
    env["CUDA_VISIBLE_DEVICES"] = ""
    cp = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(DELIVERY / "tests")],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(DELIVERY),
    )
    assert cp.returncode == 0, cp.stdout[-2000:] + cp.stderr[-2000:]
