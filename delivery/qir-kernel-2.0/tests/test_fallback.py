"""CPU-only fail-closed tests for QIR-2.0 configuration handling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hardware_detection import match_profile, validate_csv  # noqa: E402


def _profile():
    return json.loads((ROOT / "configs" / "w7900_linux.json").read_text())


def test_wrong_gfx_is_rejected():
    p = {
        "gfx": "gfx1101",
        "torch": _profile()["stack"]["torch"],
        "hip": _profile()["stack"]["hip"],
        "rocblas": _profile()["stack"]["rocblas"],
        "vram_bytes": 51_500_000_000,
    }
    ok, reason = match_profile(p, _profile())
    assert not ok and "gfx" in reason


def test_24gb_is_rejected_by_w7900_profile():
    p = {
        "gfx": "gfx1100",
        "torch": _profile()["stack"]["torch"],
        "hip": _profile()["stack"]["hip"],
        "rocblas": _profile()["stack"]["rocblas"],
        "vram_bytes": 25_700_000_000,
    }
    ok, reason = match_profile(p, _profile())
    assert not ok and "vram" in reason


def test_torch_mismatch_is_rejected():
    p = {
        "gfx": "gfx1100",
        "torch": "2.9.0",
        "hip": _profile()["stack"]["hip"],
        "rocblas": _profile()["stack"]["rocblas"],
        "vram_bytes": 51_500_000_000,
    }
    ok, reason = match_profile(p, _profile())
    assert not ok and "torch" in reason


def test_missing_csv_validator_is_rejected(tmp_path):
    csv = tmp_path / "x.csv"
    csv.write_text("Validator,PT_VERSION,2.10.0\n")
    ok, reason = validate_csv(csv, _profile())
    assert not ok and "validator" in reason


def test_rx7900xtx_profile_is_never_auto_enabled():
    cfg = json.loads((ROOT / "configs" / "rx7900xtx_linux.json").read_text())
    assert cfg["product_status"] == "TARGET_HARDWARE_PENDING"
    assert cfg["auto_enable"] is False
    assert cfg["csv"] is None
