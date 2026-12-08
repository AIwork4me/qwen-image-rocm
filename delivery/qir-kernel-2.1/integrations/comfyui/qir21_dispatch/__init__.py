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

try:
    _GEMM_STATUS = gemm_dispatch.auto_activate()
except Exception as exc:  # noqa: BLE001 - a custom node must never kill ComfyUI
    _GEMM_STATUS = None
    print(f"[qir21] exact GEMM activation error: {exc}", flush=True)

try:
    _VAE_STATUS = vae_dispatch.auto_activate()
except Exception as exc:  # noqa: BLE001
    _VAE_STATUS = None
    print(f"[qir21] VAE conv2d activation error: {exc}", flush=True)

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
