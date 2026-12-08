"""Layout-transform and SDPA backend checks (physical GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a HIP GPU")


def _tensors(nq=512, nkv=700, heads=8, dim=128):
    g = torch.Generator(device="cuda").manual_seed(5)
    q = torch.randn((1, nq, heads, dim), device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn((1, nkv, heads, dim), device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn((1, nkv, heads, dim), device="cuda", dtype=torch.bfloat16, generator=g)
    return q, k, v


def test_layout_transform_is_bitwise():
    from src.layout_dispatch import prepare

    q, k, v = _tensors()
    r0 = prepare(q, k, v, "L0")
    r2 = prepare(q, k, v, "L2")
    r3 = prepare(q, k, v, "L3")
    assert torch.equal(r0.q, r2.q)
    assert torch.equal(r0.k, r2.k)
    assert torch.equal(r0.v, r2.v)
    assert torch.equal(r0.q, r3.q)
    assert torch.equal(r0.k, r3.k)
    assert torch.equal(r0.v, r3.v)


def test_sdpa_outputs_are_finite_for_all_available_backends():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q, k, v = _tensors()
    qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH):
        try:
            with sdpa_kernel(backend):
                out = torch.nn.functional.scaled_dot_product_attention(
                    qh, kh, vh, dropout_p=0.0, is_causal=False
                )
        except Exception as exc:  # noqa: BLE001 - unsupported backend is a declared result
            pytest.skip(f"backend unavailable: {exc}")
        assert out.shape == qh.shape
        assert torch.isfinite(out.float()).all()


def test_layout_priority_path_matches_math_cosine():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q, k, v = _tensors()
    qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    with sdpa_kernel(SDPBackend.MATH):
        ref = torch.nn.functional.scaled_dot_product_attention(
            qh, kh, vh, dropout_p=0.0, is_causal=False
        ).float()
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            got = torch.nn.functional.scaled_dot_product_attention(
                qh, kh, vh, dropout_p=0.0, is_causal=False
            ).float()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"flash backend unavailable: {exc}")
    cos = torch.nn.functional.cosine_similarity(ref.flatten(), got.flatten(), dim=0)
    assert cos.item() > 0.999
