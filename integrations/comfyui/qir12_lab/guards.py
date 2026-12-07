"""Pure policy checks for QIR12 research paths; no Torch or GPU required."""

import re
from pathlib import Path


def allow_fused_eviction(requested):
    """The historical replace-mode fusion has no safe weight rebuild path."""
    if requested:
        raise RuntimeError("QIR12_DROP_FUSED is disabled pending managed weight recovery")


def singleton_conv2d_eligible(conv, x, cache_x, cache_list, cache_idx, torch):
    """Conservative research guard: never bypass a pending Comfy weight cast/patch."""
    w = getattr(conv, "weight", None)
    b = getattr(conv, "bias", None)
    padding = getattr(conv, "padding", None)
    return bool(
        cache_x is None and cache_list is None and cache_idx is None
        and getattr(torch.version, "hip", None) is not None
        and not torch.is_grad_enabled()
        and not getattr(conv, "training", True)
        and not getattr(conv, "comfy_cast_weights", True)
        and not getattr(conv, "weight_function", None)
        and not getattr(conv, "bias_function", None)
        and getattr(x.device, "type", None) == "cuda"
        and type(w) in (torch.Tensor, torch.nn.Parameter)
        and x.ndim == w.ndim == 5
        and x.shape[2] == w.shape[2] == 1
        and x.dtype == w.dtype == torch.bfloat16
        and x.device == w.device
        and getattr(conv, "_padding", None) == 0
        and isinstance(padding, tuple) and len(padding) == 3 and padding[0] == 0
        and getattr(conv, "padding_mode", None) == "zeros"
        and (
            b is None or (
                type(b) in (torch.Tensor, torch.nn.Parameter)
                and b.dtype == x.dtype and b.device == x.device
            )
        )
    )


def vram_counter_path(bdf, override="", sysfs_root="/sys/bus/pci/devices"):
    """Bind a sysfs counter to a verified PCI BDF; no card-index fallback."""
    if not isinstance(bdf, str) or not re.fullmatch(
        r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", bdf
    ):
        return None
    expected = Path(sysfs_root) / bdf.lower() / "mem_info_vram_used"
    try:
        resolved = expected.resolve(strict=True)
        if not resolved.is_file():
            return None
        if override and Path(override).resolve(strict=True) != resolved:
            return None
        return str(resolved)
    except (OSError, RuntimeError):
        return None
