"""Layout-aware attention helper used by the QIR-2.0 layout study.

Layout transforms are bitwise-identical data movement: the values do not
change.  The question is only whether a backend prefers contiguous K/V after
the prefix cache concatenation.  This module exposes the transform and keeps
the cost visible; it does not silently hide a copy.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class LayoutResult:
    q: object
    k: object
    v: object
    transform: str
    copies: int
    copied_bytes: int


def _nbytes(t) -> int:
    return int(t.numel() * t.element_size())


def prepare(q, k, v, mode: str | None = None) -> LayoutResult:
    """mode: L0 (original) | L2 (contiguous K/V) | L3 (contiguous Q/K/V)."""
    mode = (mode or os.environ.get("QIR20_ATTN_LAYOUT", "L0")).upper()
    if mode == "L0":
        return LayoutResult(q, k, v, "L0_original", 0, 0)
    if mode == "L2":
        copies = int(not k.is_contiguous()) + int(not v.is_contiguous())
        size = (0 if k.is_contiguous() else _nbytes(k)) + (0 if v.is_contiguous() else _nbytes(v))
        return LayoutResult(q, k.contiguous(), v.contiguous(), "L2_contiguous_kv", copies, size)
    if mode == "L3":
        copies = (
            int(not q.is_contiguous()) + int(not k.is_contiguous()) + int(not v.is_contiguous())
        )
        size = sum(_nbytes(t) for t in (q, k, v) if not t.is_contiguous())
        return LayoutResult(
            q.contiguous(), k.contiguous(), v.contiguous(), "L3_contiguous_qkv", copies, size
        )
    raise ValueError(f"unsupported layout mode {mode}")


def status() -> dict:
    mode = os.environ.get("QIR20_ATTN_LAYOUT", "L0").upper()
    return {
        "mode": mode,
        "default": "L0",
        "product_enabled": False,
        "reason": "layout change was measured as a research candidate; see LAYOUT_SCOREBOARD.csv",
    }
