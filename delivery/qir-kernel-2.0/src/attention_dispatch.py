"""Attention backend / F0 configuration adapter (fail-closed).

The product F0 source (``qwen_f0.py``) and the independent ``q21_target_fa``
experiment were not accessible to this mission.  ``flash_attention_tuned.json``
is therefore shipped as ``BLOCKED_DEPENDENCY`` with no tuned entries, and this
adapter refuses to change the attention path until a physically qualified
configuration exists.

The SDPA priority helper is real: it is used by the QIR-2.0 attention/layout
microbenchmarks to compare the stock ComfyUI backend order with explicit
backends.  It never changes global state outside its context manager.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "flash_attention_tuned.json"


@dataclass
class F0Status:
    enabled: bool
    reason: str
    config_status: str
    backend_available: bool


def detect_flash_attn() -> dict:
    out = {"available": False, "version": None, "triton_amd": None, "error": None}
    try:
        import flash_attn

        out["available"] = True
        out["version"] = getattr(flash_attn, "__version__", None)
        out["triton_amd"] = os.environ.get("FLASH_ATTENTION_TRITON_AMD_ENABLE")
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
    return out


def load_config() -> dict:
    try:
        return json.loads(CONFIG.read_text())
    except Exception as exc:  # noqa: BLE001
        return {"status": "INVALID", "error": str(exc), "shapes": {}}


def enable_f0(shape_key: str | None = None) -> F0Status:
    cfg = load_config()
    backend = detect_flash_attn()
    if not backend["available"]:
        return F0Status(
            False,
            f"flash_attn unavailable: {backend['error']}",
            cfg.get("status", "INVALID"),
            False,
        )
    if cfg.get("status") != "QUALIFIED":
        return F0Status(
            False, f"config status {cfg.get('status')}", cfg.get("status", "INVALID"), True
        )
    if shape_key is not None and shape_key not in cfg.get("shapes", {}):
        return F0Status(False, f"shape {shape_key} not qualified", cfg["status"], True)
    return F0Status(True, "qualified", cfg["status"], True)


_BACKEND_NAMES = {
    "flash": "FLASH_ATTENTION",
    "cudnn": "CUDNN_ATTENTION",
    "efficient": "EFFICIENT_ATTENTION",
    "math": "MATH",
}


@contextlib.contextmanager
def sdpa_priority(names: list[str]):
    """Temporarily set SDPA backend priority; restores global state on exit."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backends = []
    for name in names:
        attr = _BACKEND_NAMES.get(name.lower())
        if attr is None:
            raise ValueError(f"unknown SDPA backend {name}")
        backends.append(getattr(SDPBackend, attr))
    with sdpa_kernel(backends, set_priority=True):
        yield


def status() -> dict:
    cfg = load_config()
    return {
        "config_status": cfg.get("status"),
        "shapes": len(cfg.get("shapes", {})),
        "flash_attn": detect_flash_attn(),
        "enabled": False,
        "reason": "no physically qualified F0 configuration in this mission",
    }
