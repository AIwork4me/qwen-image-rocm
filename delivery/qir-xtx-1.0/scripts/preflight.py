#!/usr/bin/env python3
"""Preflight: read-only hardware + ROCm SDK identity check.

Exit 0 only when the GPU, the hardware floor and an *established, accepted* SDK
identity all pass.  The SDK version is read from SDK metadata; HIP is reported
separately and is never compared to the SDK target.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import guard  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="QIR-XTX preflight (read-only)")
    parser.add_argument("--json", action="store_true", help="accepted for compatibility; output is JSON")
    parser.add_argument("--require-sdk", default=guard.TARGET_SDK,
                        help="required ROCm SDK MAJOR.MINOR (default: %(default)s)")
    args = parser.parse_args()

    try:
        checked = guard.check_hardware(required_sdk=args.require_sdk)
        output = {
            "schema": "qir-xtx-preflight/2",
            "status": "PASS",
            "gpu": checked["gpu"],
            "sdk_identity": {
                "status": checked["sdk_identity"]["status"],
                "accepted": checked["sdk_identity"]["accepted"],
                "target": checked["sdk_identity"]["target"],
                "identity_sha256": checked["sdk_identity"]["identity_sha256"],
                "rejections": [r["code"] for r in checked["sdk_identity"]["rejections"]],
            },
            "runtime": guard.runtime_identity(),
            "hardware_capacity": checked["hardware_capacity"],
            "expected": {
                "arch": guard.EXPECTED_ARCH,
                "min_vram_gib": guard.EXPECTED_MIN_VRAM_GIB,
                "rocm_sdk": guard.TARGET_SDK,
            },
            "note": ("hardware capacity is not a memory profile; a later Linux GPU "
                     "qualification is still required"),
        }
        return_code = 0
    except guard.GuardError as exc:
        output = {
            "schema": "qir-xtx-preflight/2",
            "status": "FAIL",
            "layer": exc.layer,
            "code": exc.code,
            "message": exc.message,
            "detail": exc.detail,
            "runtime": guard.runtime_identity(),
        }
        return_code = 2
    print(json.dumps(output, indent=1, ensure_ascii=False, default=str))
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
