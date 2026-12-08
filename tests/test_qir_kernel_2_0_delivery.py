"""CPU-safe guards for the QIR-KERNEL-2.0 delivery package.

No GPU is required. GPU numerical evidence lives in the delivery package and
is not claimed by this CI gate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DELIVERY = Path(__file__).resolve().parents[1] / "delivery" / "qir-kernel-2.0"
sys.path.insert(0, str(DELIVERY))

from src.hardware_detection import match_profile, validate_csv  # noqa: E402


def test_w7900_profile_rejects_wrong_gfx_and_24gb():
    profile = json.loads((DELIVERY / "configs" / "w7900_linux.json").read_text())
    good = {
        "gfx": "gfx1100",
        "torch": profile["stack"]["torch"],
        "hip": profile["stack"]["hip"],
        "rocblas": profile["stack"]["rocblas"],
        "vram_bytes": 51_500_000_000,
    }
    assert match_profile(good, profile)[0]
    assert not match_profile({**good, "gfx": "gfx1101"}, profile)[0]
    assert not match_profile({**good, "vram_bytes": 25_700_000_000}, profile)[0]


def test_csv_validator_is_fail_closed(tmp_path):
    profile = json.loads((DELIVERY / "configs" / "w7900_linux.json").read_text())
    csv = tmp_path / "x.csv"
    csv.write_text("Validator,PT_VERSION,2.10.0\n")
    ok, _ = validate_csv(csv, profile)
    assert not ok


def test_unqualified_features_are_disabled():
    f0 = json.loads((DELIVERY / "configs" / "flash_attention_tuned.json").read_text())
    assert f0["status"] == "BLOCKED_DEPENDENCY" and f0["shapes"] == {}
    layout = json.loads((DELIVERY / "configs" / "attention_layout.json").read_text())
    assert layout["status"] == "NO_ESTABLISHED_GAIN_IN_MODEL"
    rx = json.loads((DELIVERY / "configs" / "rx7900xtx_linux.json").read_text())
    assert rx["product_status"] == "TARGET_HARDWARE_PENDING"


def test_rollback_and_install_scripts_exist():
    assert (DELIVERY / "scripts" / "install.sh").exists()
    assert (DELIVERY / "scripts" / "rollback.sh").exists()
    assert (DELIVERY / "scripts" / "qualify_rx7900xtx_linux.sh").exists()
