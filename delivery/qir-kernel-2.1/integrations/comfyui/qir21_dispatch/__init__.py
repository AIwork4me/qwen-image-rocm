"""ComfyUI adapter for QIR-KERNEL-2.1 exact GEMM and singleton VAE Conv2D.

Both paths are opt-in and fail closed:

  QIR21_EXACT_GEMM=off|on|auto     default off
  QIR21_VAE_CONV2D=off|config:auto|on  default off

Installation only links this directory under ``custom_nodes/``.  Importing it
never changes the ComfyUI source tree.  If a guard rejects, the stock path is
kept and the reason is recorded in the node status.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import gemm_dispatch, vae_dispatch  # noqa: E402

# The flag is an explicit process-owner contract, not a security boundary.
# Never mutate a shared worker merely because an optimization flag is present.
_off = ("", "off", "0", "false", "no", "disabled")
_managed = os.environ.get("QIR21_DEDICATED_WORKER") == "1"
_gemm_requested = os.environ.get("QIR21_EXACT_GEMM", "off").strip().lower() not in _off
_vae_requested = os.environ.get("QIR21_VAE_CONV2D", "off").strip().lower() not in _off
if (_gemm_requested or _vae_requested) and not _managed:
    raise RuntimeError("QIR21 requires an explicitly owned dedicated worker before activation")


def _retire(reason):
    # ComfyUI may catch import exceptions. An explicitly owned worker must
    # exit before serving requests rather than continue with uncertain state.
    print(f"[qir21] WORKER_RETIRED: {reason}; start a fresh stock worker", flush=True)
    os._exit(78)


try:
    _GEMM_STATUS = gemm_dispatch.auto_activate()
except Exception as exc:  # noqa: BLE001 - a custom node must never kill ComfyUI
    _GEMM_STATUS = None
    print(f"[qir21] exact GEMM activation error: {exc}", flush=True)
    if _managed and _gemm_requested:
        _retire("GEMM activation exception")

if _managed and _gemm_requested and (
    _GEMM_STATUS is None or not _GEMM_STATUS.enabled or _GEMM_STATUS.process_tainted
):
    _retire("GEMM activation rejected or tainted")

try:
    _VAE_STATUS = vae_dispatch.auto_activate()
except Exception as exc:  # noqa: BLE001
    _VAE_STATUS = None
    print(f"[qir21] VAE conv2d activation error: {exc}", flush=True)
    if _managed and _vae_requested:
        _retire("VAE activation exception")

if _managed and _vae_requested and (_VAE_STATUS is None or not _VAE_STATUS.enabled):
    _retire("VAE activation rejected; use a fresh stock worker")

if _GEMM_STATUS is not None:
    print(
        f"[qir21] exact_gemm enabled={_GEMM_STATUS.enabled} "
        f"state={_GEMM_STATUS.state} code={_GEMM_STATUS.reason_code} "
        f"csv={_GEMM_STATUS.csv_sha256}",
        flush=True,
    )
if _VAE_STATUS is not None:
    print(
        f"[qir21] vae_conv2d enabled={_VAE_STATUS.enabled} "
        f"state={_VAE_STATUS.state} code={_VAE_STATUS.reason_code}",
        flush=True,
    )


class QIR21Status:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "report"
    CATEGORY = "qir_kernel"

    def report(self):
        payload = {
            "exact_gemm": gemm_dispatch.status().to_dict(),
            "vae_conv2d": vae_dispatch.status().to_dict(),
            "env": {
                "QIR21_EXACT_GEMM": os.environ.get("QIR21_EXACT_GEMM", "off"),
                "QIR21_VAE_CONV2D": os.environ.get("QIR21_VAE_CONV2D", "off"),
                "QIR21_ALLOW_UNQUALIFIED": os.environ.get("QIR21_ALLOW_UNQUALIFIED", "0"),
            },
        }
        return (json.dumps(payload, indent=2),)


NODE_CLASS_MAPPINGS = {"QIR21Status": QIR21Status}
NODE_DISPLAY_NAME_MAPPINGS = {"QIR21Status": "QIR-2.1 Dispatch Status"}


def _counter_summary() -> dict:
    return {
        "gemm": gemm_dispatch.status().to_dict(),
        "vae": vae_dispatch.status().to_dict(),
    }


print(f"[qir21] dispatch summary {json.dumps(_counter_summary(), sort_keys=True)}", flush=True)

# Only the owned launcher supplies a unique private receipt path.
if _managed and os.environ.get("QIR21_STARTUP_RECEIPT"):
    _receipt_path = Path(os.environ["QIR21_STARTUP_RECEIPT"])
    _startup = {
        "pid": os.getpid(),
        "gemm_enabled": bool(_GEMM_STATUS and _GEMM_STATUS.enabled),
        "vae_enabled": bool(_VAE_STATUS and _VAE_STATUS.enabled),
        "tainted": bool(_GEMM_STATUS is None or _GEMM_STATUS.process_tainted),
        "actual_dispatch": "NOT_OBSERVED",
    }
    try:
        _tmp = _receipt_path.with_suffix(".tmp")
        _tmp.write_text(json.dumps(_startup))
        _tmp.replace(_receipt_path)
    except OSError:
        _retire("startup receipt write failed")
