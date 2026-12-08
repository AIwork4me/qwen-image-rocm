"""Layout helper tests (CPU logic on a HIP tensor when available)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a HIP GPU")


def test_layout_modes_preserve_values():
    from src.layout_dispatch import prepare

    g = torch.Generator(device="cuda").manual_seed(3)
    q = torch.randn((1, 512, 8, 128), device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn((1, 700, 8, 128), device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn((1, 700, 8, 128), device="cuda", dtype=torch.bfloat16, generator=g)
    qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    r0 = prepare(qh, kh, vh, "L0")
    r2 = prepare(qh, kh, vh, "L2")
    r3 = prepare(qh, kh, vh, "L3")
    assert torch.equal(r0.k, r2.k) and torch.equal(r0.v, r2.v)
    assert torch.equal(r0.q, r3.q) and torch.equal(r0.k, r3.k)
    assert r2.copies == 2 and r3.copies == 3
    assert r2.copied_bytes == kh.numel() * kh.element_size() * 2


def test_unknown_layout_mode_raises():
    from src.layout_dispatch import prepare

    x = torch.zeros((1, 4, 2, 8), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        prepare(x, x, x, "L9")
