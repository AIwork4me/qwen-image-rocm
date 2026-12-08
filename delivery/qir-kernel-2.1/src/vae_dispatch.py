"""Guarded singleton Conv3D -> Conv2D specialization for the Wan VAE.

Mathematical condition: a CausalConv3d running with input T=1, temporal
kernel=1 (or weight truncated to the last temporal tap by ComfyUI's
``autopad='causal_zero'`` fast path), temporal padding 0 and ``zeros`` padding
is exactly the corresponding 2D convolution on the squeezed tensors.  The
temporal stride/dilation cannot change the T=1 output.  This is a geometry
equivalence for any dtype; the *product* admission is deliberately limited to
Linux + HIP + BF16 + the qualified W7900 reference stack.

Integration point: ``comfy.ops.disable_weight_init.Conv3d._conv_forward``.
ComfyUI calls this from ``forward_comfy_cast_weights`` inside
``CastBiasWeightContext``, so ``cast_bias_weight``, weight patches, offload,
model reload and quantized dequantization are not bypassed.  The patch is
reversible; failure keeps the original Conv3D path.

Environment:
  QIR21_VAE_CONV2D=off|auto|on        (default off)
  QIR21_ALLOW_UNQUALIFIED=1           research only, non-W7900 devices
  QIR21_VAE_RECEIPT=/path.jsonl       write actual-dispatch receipts (sampled)
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

STATE_DISABLED = "DISABLED"
STATE_ACTIVE = "ACTIVE"
STATE_REJECTED = "REJECTED"

MAX_RECEIPTS = 256
MAX_FALLBACKS = 32


@dataclass
class VaeStatus:
    state: str = STATE_DISABLED
    enabled: bool = False
    reason_code: str = "FLAG_OFF"
    reason: str = "QIR21_VAE_CONV2D is off"
    mode: str = "off"
    install_target: str | None = None
    calls_total: int = 0
    conv2d_hits: int = 0
    fallback_conv3d: int = 0
    fallback_reasons: list = field(default_factory=list)
    receipt_path: str | None = None
    platform: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


_STATUS = VaeStatus()
_ORIG = None
_TARGET_CLS = None
_RECEIPT_FH = None


def _flag() -> str:
    return os.environ.get("QIR21_VAE_CONV2D", "off").strip().lower()


def _normalize(mode: str | None) -> str:
    mode = (mode or _flag()).strip().lower()
    if mode in ("0", "off", "false", "no", "disabled", ""):
        return "off"
    if mode in ("1", "on", "true", "yes", "enabled"):
        return "on"
    if mode == "auto":
        return "auto"
    return mode


def check_geometry(
    *,
    platform_linux: bool,
    hip: bool,
    device_type: str | None,
    input_ndim: int | None,
    weight_ndim: int | None,
    input_t: int | None,
    weight_t: int | None,
    padding,
    padding_mode: str | None,
    input_dtype: str | None,
    weight_dtype: str | None,
    quantized: bool,
    training: bool,
    extra_args: bool,
    extra_kwargs: bool,
) -> tuple[bool, str]:
    """Pure geometry/policy predicate (importable without Torch)."""
    if not platform_linux:
        return False, "OS_NOT_LINUX"
    if not hip:
        return False, "NO_HIP"
    if device_type != "cuda":
        return False, "DEVICE_NOT_HIP"
    if quantized:
        return False, "QUANTIZED_WEIGHT"
    if input_ndim != 5 or weight_ndim != 5:
        return False, "NOT_5D"
    if input_t != 1:
        return False, "INPUT_T_NOT_1"
    if weight_t is None or weight_t < 1:
        return False, "WEIGHT_T_INVALID"
    if not (isinstance(padding, (tuple, list)) and len(padding) == 3):
        return False, "PADDING_NOT_3D_TUPLE"
    if int(padding[0]) != 0:
        return False, "TEMPORAL_PADDING_NONZERO"
    if padding_mode != "zeros":
        return False, "PADDING_MODE_NOT_ZEROS"
    if input_dtype != weight_dtype:
        return False, "DTYPE_MISMATCH"
    if input_dtype != "torch.bfloat16":
        return False, "DTYPE_NOT_BF16_PRODUCT"
    if training:
        return False, "TRAINING_MODE"
    if extra_args or extra_kwargs:
        return False, "EXTRA_CALL_ARGUMENTS"
    return True, "OK_SINGLETON_BF16"


def _is_quantized(weight) -> bool:
    try:
        from comfy.ops import QuantizedTensor

        return isinstance(weight, QuantizedTensor)
    except Exception:  # noqa: BLE001
        return False


def _receipt(rec: dict) -> None:
    global _RECEIPT_FH
    path = os.environ.get("QIR21_VAE_RECEIPT")
    if not path:
        return
    try:
        if _RECEIPT_FH is None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            _RECEIPT_FH = open(path, "a", encoding="utf-8")
        _RECEIPT_FH.write(json.dumps(rec, sort_keys=True) + "\n")
        _RECEIPT_FH.flush()
    except Exception:  # noqa: BLE001 - receipts must never break decoding
        pass


def _record_fallback(reason: str) -> None:
    _STATUS.fallback_conv3d += 1
    if reason not in _STATUS.fallback_reasons:
        if len(_STATUS.fallback_reasons) >= MAX_FALLBACKS:
            return
        _STATUS.fallback_reasons.append(reason)
    if _STATUS.fallback_conv3d <= MAX_RECEIPTS:
        _receipt({"event": "conv3d_fallback", "reason": reason})


def _patched_conv_forward(self, input, weight, bias, autopad=None, *args, **kwargs):
    if autopad == "causal_zero" and weight is not None and input is not None:
        import platform as _p

        import torch

        _STATUS.calls_total += 1
        ok, reason = check_geometry(
            platform_linux=_p.system() == "Linux",
            hip=torch.version.hip is not None,
            device_type=getattr(getattr(input, "device", None), "type", None),
            input_ndim=getattr(input, "ndim", None),
            weight_ndim=getattr(weight, "ndim", None),
            input_t=int(input.shape[2]) if input.ndim == 5 else None,
            weight_t=int(weight.shape[2]) if weight.ndim == 5 else None,
            padding=getattr(self, "padding", None),
            padding_mode=getattr(self, "padding_mode", None),
            input_dtype=str(input.dtype),
            weight_dtype=str(weight.dtype),
            quantized=_is_quantized(weight),
            training=bool(getattr(self, "training", False)),
            extra_args=bool(args),
            extra_kwargs=bool(kwargs),
        )
        if ok:
            w = weight[:, :, -input.shape[2] :, :, :]
            if w.shape[2] == 1:
                _STATUS.conv2d_hits += 1
                if _STATUS.conv2d_hits <= MAX_RECEIPTS:
                    _receipt(
                        {
                            "event": "conv2d",
                            "input_shape": list(input.shape),
                            "weight_shape": list(weight.shape),
                            "effective_weight_t": int(w.shape[2]),
                            "stride": list(self.stride),
                            "padding": list(self.padding),
                            "dilation": list(self.dilation),
                            "groups": int(self.groups),
                            "dtype": str(input.dtype),
                            "bias": bias is not None,
                            "ts": round(time.time(), 6),
                        }
                    )
                return torch.nn.functional.conv2d(
                    input.squeeze(2),
                    w.squeeze(2),
                    bias,
                    stride=tuple(self.stride[1:]),
                    padding=tuple(self.padding[1:]),
                    dilation=tuple(self.dilation[1:]),
                    groups=self.groups,
                ).unsqueeze(2)
        else:
            _record_fallback(reason)
    return _ORIG(self, input, weight, bias, autopad=autopad, *args, **kwargs)


def _platform_gate(mode: str) -> tuple[bool, str, dict]:
    try:
        from .hardware_detection import detect_platform

        plat = detect_platform()
    except Exception as exc:  # noqa: BLE001
        return False, f"platform detection failed: {exc}", {}
    if plat.get("os", "").split()[0] != "Linux":
        return False, "OS_NOT_LINUX", plat
    if not plat.get("hip"):
        return False, "NO_HIP", plat
    allow_unqualified = os.environ.get("QIR21_ALLOW_UNQUALIFIED", "0") == "1"
    w7900 = (
        plat.get("gfx") == "gfx1100"
        and 51_000_000_000 <= int(plat.get("vram_bytes", 0)) <= 52_000_000_000
    )
    if mode == "auto" and not w7900:
        return False, "AUTO_REQUIRES_QUALIFIED_W7900", plat
    if mode == "on" and not w7900 and not allow_unqualified:
        return False, "UNQUALIFIED_DEVICE_REQUIRES_QIR21_ALLOW_UNQUALIFIED", plat
    return True, "OK_PLATFORM", plat


def enable_vae_conv2d(mode: str | None = None) -> VaeStatus:
    global _STATUS, _ORIG, _TARGET_CLS
    mode_n = _normalize(mode)
    if mode_n == "off":
        uninstall()
        _STATUS.reason_code = "FLAG_OFF"
        _STATUS.reason = "QIR21_VAE_CONV2D is off"
        _STATUS.mode = "off"
        return _STATUS
    if _STATUS.enabled and _STATUS.mode == mode_n:
        _STATUS.reason_code = "ALREADY_ACTIVE_IDEMPOTENT"
        return _STATUS
    ok, why, plat = _platform_gate(mode_n)
    _STATUS.platform = plat
    _STATUS.mode = mode_n
    if not ok:
        _STATUS.state = STATE_REJECTED
        _STATUS.enabled = False
        _STATUS.reason_code = why
        _STATUS.reason = "platform gate rejected VAE conv2d"
        return _STATUS
    try:
        import comfy.ops as cops
    except Exception as exc:  # noqa: BLE001
        _STATUS.state = STATE_REJECTED
        _STATUS.enabled = False
        _STATUS.reason_code = "COMFYUI_NOT_IMPORTABLE"
        _STATUS.reason = str(exc)
        return _STATUS
    cls = cops.disable_weight_init.Conv3d
    if "_conv_forward" not in cls.__dict__:
        _STATUS.state = STATE_REJECTED
        _STATUS.enabled = False
        _STATUS.reason_code = "INTEGRATION_POINT_MISSING"
        _STATUS.reason = "comfy.ops.disable_weight_init.Conv3d._conv_forward not found"
        return _STATUS
    try:
        import inspect

        src = inspect.getsource(cls.__dict__["_conv_forward"])
        if "input.squeeze(2)" in src and "conv2d(" in src:
            _STATUS.state = STATE_DISABLED
            _STATUS.enabled = False
            _STATUS.reason_code = "NATIVE_UPSTREAM_PATH_PRESENT"
            _STATUS.reason = (
                "ComfyUI already contains the single-frame Conv2D path; "
                "refusing to double-specialize"
            )
            return _STATUS
    except Exception:  # noqa: BLE001
        pass
    if not _STATUS.enabled:
        _TARGET_CLS = cls
        _ORIG = cls.__dict__["_conv_forward"]
        cls._conv_forward = _patched_conv_forward
    _STATUS.state = STATE_ACTIVE
    _STATUS.enabled = True
    _STATUS.reason_code = "OK_ACTIVE"
    _STATUS.reason = "singleton BF16 CUDA Conv3D temporal-1 path uses MIOpen conv2d"
    _STATUS.install_target = f"{cls.__module__}.{cls.__qualname__}._conv_forward"
    _STATUS.receipt_path = os.environ.get("QIR21_VAE_RECEIPT")
    return _STATUS


def uninstall() -> VaeStatus:
    global _STATUS, _ORIG, _TARGET_CLS, _RECEIPT_FH
    if _TARGET_CLS is not None and _ORIG is not None:
        try:
            _TARGET_CLS._conv_forward = _ORIG
        except Exception:  # noqa: BLE001
            pass
    _ORIG = None
    _TARGET_CLS = None
    _STATUS.state = STATE_DISABLED
    _STATUS.enabled = False
    _STATUS.reason_code = "UNINSTALLED"
    _STATUS.reason = "original Conv3D path restored"
    if _RECEIPT_FH is not None:
        try:
            _RECEIPT_FH.close()
        except Exception:  # noqa: BLE001
            pass
        _RECEIPT_FH = None
    return _STATUS


def status() -> VaeStatus:
    return _STATUS


def auto_activate() -> VaeStatus:
    mode = _flag()
    if mode in ("0", "off", "false", "no", "disabled", ""):
        return _STATUS
    return enable_vae_conv2d(mode=mode)
