"""Runtime feature guards shared by the QIR-2.0 adapters.

No silent fallback: every guard returns an explicit reason and the caller must
keep the original path when a guard rejects.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class GuardResult:
    ok: bool
    reason: str


def require_env_flag(name: str, default: str = "0") -> str:
    return os.environ.get(name, default).strip().lower()


def linux_only() -> GuardResult:
    import platform

    if platform.system() != "Linux":
        return GuardResult(False, "QIR-KERNEL-2.0 is Linux-only")
    return GuardResult(True, "linux")


def hip_gpu() -> GuardResult:
    try:
        import torch

        if not torch.cuda.is_available() or torch.version.hip is None:
            return GuardResult(False, "no HIP GPU visible")
    except Exception as exc:  # noqa: BLE001
        return GuardResult(False, f"torch/HIP unavailable: {exc}")
    return GuardResult(True, "hip")


def bf16_only(tensor) -> GuardResult:
    try:
        import torch

        if tensor.dtype != torch.bfloat16:
            return GuardResult(False, f"dtype {tensor.dtype} is not bfloat16")
    except Exception as exc:  # noqa: BLE001
        return GuardResult(False, f"tensor check failed: {exc}")
    return GuardResult(True, "bf16")


def unsupported_feature(name: str) -> GuardResult:
    """Explicit marker for research paths that were not admitted to products."""
    return GuardResult(False, f"{name} is not qualified for product use")
