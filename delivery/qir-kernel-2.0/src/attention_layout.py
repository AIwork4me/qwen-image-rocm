"""Qwen-Image 2.1-only contiguous K/V layout optimization (EXACT data movement).

Status: NO_ESTABLISHED_GAIN_IN_MODEL (research negative, default off).

Standalone evidence (W7900, BF16, ComfyUI 0.43.0 SDPA flash):
* q=16512, kv=16564: attention call 331.8 ms -> 231.4 ms (-30.3%) with the
  K/V copy included; output bitwise equal to the strided path.
* q<=12288: the copy costs more than it saves.

The in-model end-to-end gain was not established: the fresh 2752x1536 A/B
showed exact GEMM 254.672 s vs baseline 270.1 s (the layout arm was within
clock drift). This module is kept for research only and is not imported by the
product adapter.

Scoping: a thread-local marker is raised only inside
``QwenImage21Transformer2DModel.forward``.  The global SDPA wrapper therefore
no-ops for every other model and never changes unrelated backends.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

from .hardware_detection import detect_platform, load_profile, match_profile

DEFAULT_MIN_Q = 15000
DEFAULT_PROFILE = "w7900_linux.json"


@dataclass
class LayoutStatus:
    enabled: bool
    reason: str
    mode: str
    min_q: int
    hits: int = 0
    copied_bytes: int = 0
    platform: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "reason": self.reason,
            "mode": self.mode,
            "min_q": self.min_q,
            "hits": self.hits,
            "copied_bytes": self.copied_bytes,
            "platform": self.platform,
        }


_STATUS: LayoutStatus | None = None
_TLS = threading.local()
_INSTALLED = False


def _flag() -> str:
    return os.environ.get("QIR20_ATTN_LAYOUT_CONTIG", "off").strip().lower()


def _install(min_q: int) -> LayoutStatus:
    global _INSTALLED, _STATUS
    try:
        import comfy.ldm.qwen_image21.model as m21
        import comfy.ops as cops
        import torch
    except Exception as exc:  # noqa: BLE001
        _STATUS = LayoutStatus(False, f"ComfyUI/Qwen module unavailable: {exc}", "auto", min_q)
        return _STATUS

    status = _STATUS or LayoutStatus(False, "not enabled", "auto", min_q)

    if not _INSTALLED:
        orig_sdpa = cops.scaled_dot_product_attention
        orig_optimized = m21.optimized_attention

        def sdpa_wrapper(q, k, v, *args, **kwargs):
            try:
                if (
                    getattr(_TLS, "in_qwen", 0) > 0
                    and torch.is_tensor(q)
                    and q.dtype == torch.bfloat16
                    and q.dim() == 4
                    and q.device.type != "cpu"
                    and q.shape[-2] >= min_q
                ):
                    k = k.contiguous()
                    v = v.contiguous()
                    _STATUS.hits += 1
                    _STATUS.copied_bytes += (k.numel() + v.numel()) * k.element_size()
            except Exception:  # noqa: BLE001 - fail closed, never break the model
                pass
            return orig_sdpa(q, k, v, *args, **kwargs)

        def optimized_wrapper(*args, **kwargs):
            depth = getattr(_TLS, "in_qwen", 0)
            _TLS.in_qwen = depth + 1
            try:
                return orig_optimized(*args, **kwargs)
            finally:
                _TLS.in_qwen = depth

        cops.scaled_dot_product_attention = sdpa_wrapper
        m21.optimized_attention = optimized_wrapper
        _INSTALLED = True

    status.enabled = True
    status.reason = "Qwen-Image 2.1 contiguous K/V enabled"
    status.min_q = min_q
    _STATUS = status
    return status


def enable_attention_layout(mode: str | None = None, min_q: int | None = None) -> LayoutStatus:
    global _STATUS
    mode = (mode or _flag()).lower()
    min_q = int(os.environ.get("QIR20_ATTN_LAYOUT_MIN_Q", min_q or DEFAULT_MIN_Q))
    if mode in ("0", "off", "false", "no", "disabled"):
        _STATUS = LayoutStatus(False, "disabled by QIR20_ATTN_LAYOUT_CONTIG=off", "off", min_q)
        return _STATUS
    try:
        platform = detect_platform()
        profile = load_profile(DEFAULT_PROFILE)
        ok, reason = match_profile(platform, profile)
    except Exception as exc:  # noqa: BLE001
        _STATUS = LayoutStatus(False, f"platform check failed: {exc}", mode, min_q)
        return _STATUS
    if not ok:
        _STATUS = LayoutStatus(
            False, f"platform not qualified: {reason}", mode, min_q, platform=platform
        )
        return _STATUS
    _STATUS = LayoutStatus(False, "installing", mode, min_q, platform=platform)
    st = _install(min_q)
    print(f"[qir20] attention_layout enabled={st.enabled} min_q={min_q}", flush=True)
    return st


def status() -> LayoutStatus | None:
    return _STATUS


def _auto_install() -> None:
    if _flag() in ("0", "off", "false", "no", "disabled"):
        return
    try:
        st = enable_attention_layout()
        if not st.enabled:
            print(f"[qir20] attention_layout disabled: {st.reason}", flush=True)
    except Exception:  # noqa: BLE001
        pass


if os.environ.get("QIR20_AUTO_INSTALL", "1").lower() not in ("0", "false", "no"):
    _auto_install()
