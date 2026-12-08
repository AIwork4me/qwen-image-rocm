import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_default_flags_are_off(monkeypatch):
    monkeypatch.delenv("QIR21_EXACT_GEMM", raising=False)
    monkeypatch.delenv("QIR21_VAE_CONV2D", raising=False)
    from src import gemm_dispatch, vae_dispatch

    st = gemm_dispatch.enable_exact_gemm(mode=None)
    assert not st.enabled and st.reason_code == "FLAG_OFF"
    assert not vae_dispatch.enable_vae_conv2d(mode=None).enabled


def test_rx7900xtx_profile_is_pending():
    p = json.loads((ROOT / "configs" / "rx7900xtx_linux_pending.json").read_text())
    assert p["product_status"] == "TARGET_HARDWARE_PENDING"
    assert p["auto_enable_allowed"] is False


def test_w7900_profile_does_not_auto_enable():
    p = json.loads((ROOT / "configs" / "w7900_linux_qir21.json").read_text())
    assert p["auto_enable_allowed"] is False


def test_qualified_shapes_match_table():
    from src.solution_table import parse_table, qualified_shape_keys

    t = parse_table(
        ROOT / "configs" / "gemm_exact_w7900_linux.csv", require_terminating_newline=False
    )
    keys = qualified_shape_keys(ROOT / "configs" / "qualified_shapes.json")
    assert {r.shape_key for r in t.rows} == keys


def test_no_forced_env_var_in_test_process():
    for key in ("PYTORCH_TUNABLEOP_ENABLED", "PYTORCH_TUNABLEOP_FILENAME"):
        assert os.environ.get(key) in (None, "")
