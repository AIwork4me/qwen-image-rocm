"""Triton AMD libdevice.rint RCA probe (QIR-1.2 H04)."""

from __future__ import annotations

import json
import sys


def main():
    rec = {"python": sys.version.split()[0]}
    try:
        import torch

        rec["torch"] = torch.__version__
        rec["hip"] = torch.version.hip
    except Exception as exc:  # noqa: BLE001
        rec["torch_error"] = repr(exc)
    try:
        import triton
        import triton.language as tl

        rec["triton"] = triton.__version__
        try:
            from triton.language.extra import libdevice

            rec["libdevice_module"] = True
            rec["has_rint"] = hasattr(libdevice, "rint")
            rec["has_nearbyint"] = hasattr(libdevice, "nearbyint")
            rec["attrs_sample"] = [a for a in dir(libdevice) if "rint" in a.lower()]
        except Exception as exc:  # noqa: BLE001
            rec["libdevice_module"] = False
            rec["libdevice_error"] = repr(exc)
        try:
            import torch

            @triton.jit
            def k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
                off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = off < n
                x = tl.load(x_ptr + off, mask=m, other=0.0)
                tl.store(y_ptr + off, libdevice.rint(x), mask=m)

            x = torch.randn(256, device="cuda")
            y = torch.empty_like(x)
            k[(1,)](x, y, 256, BLOCK=256)
            torch.cuda.synchronize()
            rec["compile_and_run"] = "PASS"
        except Exception as exc:  # noqa: BLE001
            rec["compile_and_run"] = "FAIL"
            rec["compile_error"] = repr(exc)[:800]
    except Exception as exc:  # noqa: BLE001
        rec["triton"] = "unavailable"
        rec["triton_error"] = repr(exc)[:400]
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
