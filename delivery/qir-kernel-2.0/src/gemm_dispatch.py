"""Fail-closed, shape-aware exact-GEMM dispatch for Qwen-Image 2.1 BF16.

What it does
------------
PyTorch's ROCm GEMM heuristic picks a rocBLAS/hipBLASLt solution that is not
always the fastest one.  QIR-KERNEL-2.0 enumerated the rocBLAS solutions for
the real Qwen-Image 2.1 BF16 Linear shapes on gfx1100, kept only solutions
whose output is *bitwise identical* to the stock PyTorch result, and selected
the fastest bitwise-identical solution per shape.  The selected solutions are
shipped as a PyTorch TunableOp CSV file.

The dispatcher uses PyTorch's TunableOp only as a lookup table:

* ``tuning_enable(False)`` is mandatory: no search ever runs on a customer
  device.  A shape that is not in the shipped CSV keeps the original PyTorch
  path (fail-closed).
* Every CSV row is bound to PyTorch / HIP / rocBLAS / hipBLASLt / gfx1100
  validator strings.  A stack change makes PyTorch reject the CSV; the
  dispatcher then leaves the process on the original path.
* A hardware/software profile must match before the CSV is loaded.  The
  W7900 profile is qualified.  The RX 7900 XTX profile is deliberately
  ``TARGET_HARDWARE_PENDING`` and therefore never auto-enabled.

Feature flag
------------
``QIR20_EXACT_GEMM`` = ``auto`` (default) | ``on`` | ``off``
``QIR20_GEMM_LOG``   = ``1`` to log which Linear shapes were observed.

Explicit ``on`` still requires a matching, validated profile; it is a way to
re-run qualification, not a way to bypass it.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .hardware_detection import (
    detect_platform,
    fingerprint,
    match_profile,
    validate_csv,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DEFAULT_PROFILE = "w7900_linux.json"
DEFAULT_CSV = "gemm_exact_w7900_linux.csv"


@dataclass
class DispatchStatus:
    enabled: bool
    reason: str
    mode: str
    profile_id: str | None = None
    csv_path: str | None = None
    entries: int = 0
    platform: dict = field(default_factory=dict)
    fingerprint: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


_STATUS: DispatchStatus | None = None
_HITS: dict[str, int] = {}


def _read_flag() -> str:
    return os.environ.get("QIR20_EXACT_GEMM", "auto").strip().lower()


def _count_entries(csv_path: Path) -> int:
    n = 0
    for line in csv_path.read_text().splitlines():
        if line and not line.startswith("Validator,"):
            n += 1
    return n


def _disable(status: DispatchStatus, reason: str) -> DispatchStatus:
    status.enabled = False
    status.reason = reason
    try:
        import torch.cuda.tunable as tunable

        if tunable.is_enabled():
            tunable.enable(False)
    except Exception:  # noqa: BLE001 - never break the host runtime
        pass
    return status


def enable_exact_gemm(
    mode: str | None = None,
    profile_name: str = DEFAULT_PROFILE,
    csv_name: str = DEFAULT_CSV,
    config_dir: Path | None = None,
) -> DispatchStatus:
    """Enable the qualified exact-GEMM lookup table or fail closed."""
    global _STATUS
    mode = (mode or _read_flag()).lower()
    cfg = Path(config_dir) if config_dir else CONFIG_DIR
    if mode in ("0", "off", "false", "no", "disabled"):
        _STATUS = DispatchStatus(False, "disabled by QIR20_EXACT_GEMM=off", "off")
        return _STATUS

    try:
        platform = detect_platform()
    except Exception as exc:  # noqa: BLE001
        _STATUS = _disable(
            DispatchStatus(False, f"platform detection failed: {exc}", mode), str(exc)
        )
        return _STATUS

    status = DispatchStatus(
        enabled=False,
        reason="not enabled",
        mode=mode,
        platform=platform,
        fingerprint=fingerprint(platform),
    )
    try:
        profile = json.loads((cfg / profile_name).read_text())
    except Exception as exc:  # noqa: BLE001
        _STATUS = _disable(status, f"profile missing/invalid: {exc}")
        return _STATUS

    status.profile_id = profile.get("profile_id")
    ok, reason = match_profile(platform, profile)
    if not ok:
        _STATUS = _disable(status, f"platform not qualified: {reason}")
        return _STATUS

    if profile.get("product_status") not in ("W7900_QUALIFIED",):
        _STATUS = _disable(
            status,
            f"profile {status.profile_id} product_status={profile.get('product_status')}",
        )
        return _STATUS

    csv_path = cfg / csv_name
    if not csv_path.exists():
        _STATUS = _disable(status, f"CSV missing: {csv_path}")
        return _STATUS
    ok, reason = validate_csv(csv_path, profile)
    if not ok:
        _STATUS = _disable(status, f"CSV rejected: {reason}")
        return _STATUS

    try:
        import torch.cuda.tunable as tunable

        tunable.enable(True)
        tunable.tuning_enable(False)  # never tune on a customer device
        tunable.set_filename(str(csv_path))
        loaded = bool(tunable.read_file(str(csv_path)))
        if not loaded or not tunable.is_enabled() or tunable.tuning_is_enabled():
            return _disable(status, "TunableOp rejected the CSV or tuning is enabled")
    except Exception as exc:  # noqa: BLE001
        return _disable(status, f"TunableOp unavailable: {exc}")

    status.enabled = True
    status.reason = "exact GEMM lookup table active; unknown shapes use stock PyTorch"
    status.csv_path = str(csv_path)
    status.entries = _count_entries(csv_path)
    _STATUS = status
    return status


def status() -> DispatchStatus | None:
    return _STATUS


def install_hit_logger(enable: bool | None = None) -> None:
    """Opt-in Shape-hit counter for verification (not a hot-path default)."""
    global _HITS
    if enable is None:
        enable = os.environ.get("QIR20_GEMM_LOG", "0").lower() in ("1", "true", "yes")
    if not enable or _HITS:
        return
    import torch.nn.functional as F

    orig = F.linear

    def logged(inp, weight, bias=None):
        try:
            m = int(inp.numel() // inp.shape[-1])
            n = int(weight.shape[0])
            k = int(weight.shape[1])
            key = f"{m}x{n}x{k}"
            _HITS[key] = _HITS.get(key, 0) + 1
        except Exception:  # noqa: BLE001
            pass
        return orig(inp, weight, bias)

    F.linear = logged


def hit_counts() -> dict[str, int]:
    return dict(sorted(_HITS.items()))


def qualified_shapes() -> dict:
    return json.loads((CONFIG_DIR / "qualified_shapes.json").read_text())


def is_qualified_shape(m: int, n: int, k: int) -> bool:
    key = f"{m}x{n}x{k}"
    return key in qualified_shapes().get("shapes", {})


def _auto_install() -> None:
    try:
        st = enable_exact_gemm()
    except Exception:  # noqa: BLE001 - a custom-node import must never kill ComfyUI
        return
    print(
        f"[qir20] exact_gemm enabled={st.enabled} profile={st.profile_id} "
        f"entries={st.entries} reason={st.reason}",
        flush=True,
    )
    install_hit_logger()


if os.environ.get("QIR20_EXACT_GEMM", "auto").strip().lower() not in (
    "0",
    "off",
    "false",
    "no",
    "disabled",
):
    if os.environ.get("QIR20_AUTO_INSTALL", "1").lower() not in ("0", "false", "no"):
        _auto_install()
