"""Fail-closed tests for the editing-attention contract.

These tests exercise the guard semantics only.  They do not claim that a
product F0 editing path was physically verified: the product source was not
accessible (see PRODUCT_OWNER_REQUIRED_INPUTS.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.editing_attention import (  # noqa: E402
    EditingAttentionContract,
    make_editing_attention,
    validate_contract,
)


def _contract(**kw):
    base = dict(
        # SDPA layout (B, H, N, D)
        q_shape=(1, 32, 4096, 128),
        k_shape=(1, 32, 4096 + 52 + 1024, 128),
        v_shape=(1, 32, 4096 + 52 + 1024, 128),
        dtype="torch.bfloat16",
        device="cuda:0",
        head_dim=128,
        prefix_len=52 + 1024,
        reference_tokens=1024,
        target_tokens=4096,
        has_mask=False,
        mask_dtype=None,
        cache_fill=False,
        cache_hit=True,
        rope_positions_unchanged=True,
        output_order_unchanged=True,
    )
    base.update(kw)
    return EditingAttentionContract(**base)


def test_valid_contract():
    d = validate_contract(_contract())
    assert d.use_candidate, d.reason


def test_reference_longer_than_prefix_rejected():
    d = validate_contract(_contract(reference_tokens=2048))
    assert not d.use_candidate and "prefix" in d.reason


def test_kv_shorter_than_prefix_plus_target_rejected():
    d = validate_contract(_contract(k_shape=(1, 32, 512, 128), v_shape=(1, 32, 512, 128)))
    assert not d.use_candidate and "kv_length" in d.reason


def test_rope_or_output_order_change_rejected():
    assert not validate_contract(_contract(rope_positions_unchanged=False)).use_candidate
    assert not validate_contract(_contract(output_order_unchanged=False)).use_candidate


def test_fallback_by_default(monkeypatch):
    monkeypatch.delenv("QIR20_EDITING_F0", raising=False)
    calls = {"orig": 0, "cand": 0}

    def orig(*a, **k):
        calls["orig"] += 1
        return "orig"

    def cand(*a, **k):
        calls["cand"] += 1
        return "cand"

    fn = make_editing_attention(orig, cand, _contract(), logger=lambda *_: None)
    assert fn() == "orig"
    assert calls == {"orig": 1, "cand": 0}


def test_candidate_exception_falls_back(monkeypatch):
    monkeypatch.setenv("QIR20_EDITING_F0", "1")

    def orig(*a, **k):
        return "orig"

    def cand(*a, **k):
        raise RuntimeError("boom")

    fn = make_editing_attention(orig, cand, _contract(), logger=lambda *_: None)
    assert fn() == "orig"
