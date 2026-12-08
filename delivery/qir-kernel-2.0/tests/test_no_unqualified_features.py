"""Guards: unqualified research paths must never be enabled by default."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import attention_dispatch, editing_attention  # noqa: E402


def test_f0_config_is_blocked_and_empty():
    cfg = json.loads((ROOT / "configs" / "flash_attention_tuned.json").read_text())
    assert cfg["status"] == "BLOCKED_DEPENDENCY"
    assert cfg["shapes"] == {}
    assert attention_dispatch.load_config()["status"] == "BLOCKED_DEPENDENCY"


def test_editing_is_not_enabled_by_default(monkeypatch):
    monkeypatch.delenv("QIR20_EDITING_F0", raising=False)
    st = editing_attention.status()
    assert st["status"] == "INTEGRATION_NOT_PHYSICALLY_VERIFIED"
    assert st["enabled"] is False


def test_layout_negative_is_not_product_enabled():
    cfg = json.loads((ROOT / "configs" / "attention_layout.json").read_text())
    assert cfg["status"] == "NO_ESTABLISHED_GAIN_IN_MODEL"
    assert cfg["min_q_length"] >= 15000
    assert "NOT SHIPPED" in cfg["decision"]


def test_mlp_fusion_is_documented_no_go():
    readme = ROOT / "src" / "mlp_fusion" / "README.md"
    assert readme.exists()
    assert "NO_GO" in readme.read_text()
