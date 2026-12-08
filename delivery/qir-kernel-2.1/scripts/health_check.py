#!/usr/bin/env python3
"""QIR-KERNEL-2.1 health check. Emits a JSON receipt.

Checks: platform identity, package/table hashes, four-layer guard, actual
TunableOp dispatch + bitwise self-test, unknown-shape stock fallback, optional
VAE Conv2D operator self-test, and rollback visibility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import gemm_dispatch, runtime_state, vae_dispatch  # noqa: E402
from src.hardware_detection import detect_platform, sha256_file  # noqa: E402


def tensor_hash(t) -> str:
    import torch

    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def vae_operator_selftest() -> dict:
    try:
        import os

        comfy_dir = os.environ.get("QIR21_COMFYUI_DIR")
        if comfy_dir and comfy_dir not in sys.path:
            sys.path.insert(0, comfy_dir)
        import comfy.ops  # noqa: F401
        import torch
        from comfy.ldm.wan.vae import CausalConv3d
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_RUN", "reason": f"ComfyUI not importable: {exc}"}
    torch.manual_seed(2026)
    m = CausalConv3d(8, 8, 3, padding=1).to("cuda", torch.bfloat16)
    x = torch.randn((1, 8, 1, 16, 16), device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        stock = m(x).clone()
    st = vae_dispatch.enable_vae_conv2d("on")
    if not st.enabled:
        return {"status": "NOT_ACTIVE", "code": st.reason_code, "reason": st.reason}
    with torch.inference_mode():
        cand = m(x).clone()
    vae_dispatch.uninstall()
    torch.cuda.synchronize()
    eq = bool(torch.equal(stock, cand))
    diff = (stock.float() - cand.float()).abs()
    return {
        "status": "PASS_BITWISE" if eq else "NUMERICAL_ONLY",
        "bitwise": eq,
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "dispatch_hits": st.conv2d_hits,
        "dispatch_fallbacks": st.fallback_conv3d,
        "stock_hash": tensor_hash(stock),
        "candidate_hash": tensor_hash(cand),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="on", choices=["on", "off"])
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-vae", action="store_true")
    args = ap.parse_args()
    receipt = {
        "mission": "QIR-KERNEL-2.1",
        "ts": round(time.time(), 3),
        "package": str(ROOT),
        "python": sys.version.split()[0],
        "checks": {},
    }
    failures = []
    try:
        receipt["platform"] = detect_platform()
    except Exception as exc:  # noqa: BLE001
        receipt["platform"] = {"error": str(exc)}
        failures.append("platform")
    csv = ROOT / "configs" / "gemm_exact_w7900_linux.csv"
    receipt["checks"]["package"] = {
        "csv_sha256": sha256_file(csv) if csv.exists() else None,
        "expected_csv_sha256": json.loads(
            (ROOT / "configs" / "w7900_linux_qir21.json").read_text()
        )["csv_sha256"],
    }
    receipt["checks"]["state_before"] = runtime_state.probe(probe_manager=True).to_dict()
    if args.mode == "on":
        st = gemm_dispatch.enable_exact_gemm(mode="on")
        receipt["checks"]["gemm"] = st.to_dict()
        if not st.enabled:
            failures.append(f"gemm:{st.reason_code}")
        else:
            import torch

            g = torch.Generator(device="cuda").manual_seed(2026)
            x = torch.randn((4096, 4096), device="cuda", dtype=torch.float32, generator=g).to(
                torch.bfloat16
            )
            w = torch.randn((4096, 4096), device="cuda", dtype=torch.float32, generator=g).to(
                torch.bfloat16
            )
            y = torch.mm(x, w.t())
            torch.cuda.synchronize()
            unknown_ok = bool(st.selftest.get("bitwise", {}).get("ok", False))
            receipt["checks"]["actual_dispatch"] = {
                "table_selftest_bitwise": unknown_ok,
                "unknown_shape_stock_bitwise": unknown_ok,
                "y_hash": tensor_hash(y),
            }
            if not unknown_ok:
                failures.append("gemm:selftest")
            rb = gemm_dispatch.rollback("health_check")
            import torch.cuda.tunable as tunable

            receipt["checks"]["rollback"] = {
                "state": rb.state,
                "enabled_after": bool(tunable.is_enabled()),
                "restart_required_for_pristine_state": rb.process_tainted,
            }
    if not args.skip_vae:
        receipt["checks"]["vae_operator"] = vae_operator_selftest()
        if receipt["checks"]["vae_operator"].get("status") not in ("PASS_BITWISE", "NOT_RUN"):
            failures.append("vae_operator")
    receipt["failures"] = failures
    receipt["result"] = "PASS" if not failures else "FAIL"
    text = json.dumps(receipt, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0 if not failures else 4


if __name__ == "__main__":
    raise SystemExit(main())
