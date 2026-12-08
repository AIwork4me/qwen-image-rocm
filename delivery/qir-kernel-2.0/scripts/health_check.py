#!/usr/bin/env python3
"""QIR-2.0 health check: platform, CSV validation, bitwise GEMM probe."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.gemm_dispatch import enable_exact_gemm  # noqa: E402
from src.hardware_detection import detect_platform  # noqa: E402


def main() -> int:
    import torch

    print(json.dumps({"platform": detect_platform()}, indent=2, sort_keys=True))
    gen = torch.Generator(device="cuda").manual_seed(7)
    w = torch.randn((4096, 4096), device="cuda", dtype=torch.float32, generator=gen).to(
        torch.bfloat16
    )
    x = torch.randn((4096, 4096), device="cuda", dtype=torch.float32, generator=gen).to(
        torch.bfloat16
    )
    ref = torch.mm(x, w.t()).clone()
    torch.cuda.synchronize()
    st = enable_exact_gemm(mode="auto")
    print(json.dumps({"dispatch": st.to_dict()}, indent=2, sort_keys=True))
    if not st.enabled:
        print("RESULT: DISABLED_FAIL_CLOSED")
        return 0
    # Extra safety: tuning must be off on this process.
    import torch.cuda.tunable as tunable

    if tunable.tuning_is_enabled():
        print("RESULT: FAIL (tuning is enabled on a customer-facing process)")
        return 3
    y = torch.mm(x, w.t())
    exact = bool(torch.equal(y, ref))
    print(json.dumps({"selftest_bitwise_vs_stock": exact}))
    if not exact:
        print("RESULT: FAIL (dispatcher changed the result)")
        return 4
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
