"""ComfyUI adapter for QIR-KERNEL-2.0 exact BF16 GEMM dispatch.

Install (idempotent):
    scripts/install.sh /path/to/ComfyUI

The adapter only loads a validated PyTorch TunableOp lookup table; it never
tunes on the customer device.  Without a matching qualified profile the process
stays on the stock PyTorch GEMM path.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import gemm_dispatch  # noqa: E402

# attention_layout is a research negative (NO_ESTABLISHED_GAIN_IN_MODEL);
# it is intentionally not imported by the product adapter.


class QIR20ExactGemmStatus:
    """Report dispatch status and (optionally) observed Linear shapes."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "report"
    CATEGORY = "qir_kernel"

    def report(self):
        st = gemm_dispatch.status()
        payload = {
            "status": st.to_dict() if st else None,
            "hits": gemm_dispatch.hit_counts(),
            "env": {
                "QIR20_EXACT_GEMM": os.environ.get("QIR20_EXACT_GEMM", "auto"),
                "QIR20_GEMM_LOG": os.environ.get("QIR20_GEMM_LOG", "0"),
            },
        }
        return (json.dumps(payload, indent=2),)


NODE_CLASS_MAPPINGS = {"QIR20ExactGemmStatus": QIR20ExactGemmStatus}
NODE_DISPLAY_NAME_MAPPINGS = {"QIR20ExactGemmStatus": "QIR-2.0 Exact GEMM Status"}

if os.environ.get("QIR20_GEMM_LOG", "0").lower() in ("1", "true", "yes"):
    gemm_dispatch.install_hit_logger(True)
