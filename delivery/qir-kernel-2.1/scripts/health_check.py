#!/usr/bin/env python3
"""QIR-KERNEL-2.1 health check with explicit, non-overclaiming modes.

Modes and success conditions
  package    Package installed/integrity/table/profile/evidence references valid.
             No GPU is required.  Exit 0 on success, 5 on failure.
  preflight  Environment + four-layer guard preflight; no activation.
             Requires a live GPU/profile match.  Exit 6 on failure.
  runtime    Real GPU activation + numerical self-test + rollback; dispatch not inferred.
             Exit 7 on failure.
  physical   runtime + mandatory real VAE operator self-test.  This is an
             operator-level physical self-test, NOT product admission.
             Exit 8 on failure.
  on/off     Legacy aliases: on -> runtime, off -> stock visibility (no GPU OK).

rc=0 never means "product qualified".  Product admission is always reported as
PRODUCT_ADMISSION_NOT_ESTABLISHED.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import dispatch_oracle, gemm_dispatch, runtime_state, vae_dispatch  # noqa: E402
from src.hardware_detection import detect_platform, sha256_file  # noqa: E402


def tensor_hash(t) -> str:
    import torch

    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def package_check() -> dict:
    from src.solution_table import parse_table

    profile = json.loads((ROOT / "configs" / "w7900_linux_qir21.json").read_text())
    table = parse_table(
        ROOT / "configs" / "gemm_exact_w7900_linux.csv",
        expected_sha256=profile.get("csv_sha256"),
        expected_validators=profile.get("csv_validators"),
        expected_entries=profile.get("csv_entries"),
    )
    manifest_path = ROOT / "ARTIFACT_MANIFEST.json"
    manifest = {"present": manifest_path.exists(), "verified": False, "errors": []}
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text())
        bad = []
        entries = man.get("sha256", {})
        if not entries or len(entries) != man.get("file_count"):
            bad.append("manifest_count")
        for rel, want in entries.items():
            p = ROOT / rel
            if Path(rel).is_absolute() or ".." in Path(rel).parts or p.resolve() != ROOT / rel:
                bad.append(f"unsafe:{rel}")
            elif not p.is_file():
                bad.append(f"missing:{rel}")
            elif sha256_file(p) != want:
                bad.append(f"hash:{rel}")
        manifest["verified"] = not bad
        manifest["errors"] = bad[:20]
    qualified = json.loads((ROOT / "configs" / "qualified_shapes.json").read_text())
    evidence_errors = []
    for key, row in qualified.get("shapes", {}).items():
        for field in ("evidence", "microbench_evidence", "stock_microbench_evidence"):
            value = row.get(field)
            if value and not (ROOT / value).exists():
                evidence_errors.append(f"{key}:{field}:{value}")
    return {
        "package_installed": True,
        "package_integrity_valid": bool(manifest["verified"]),
        "solution_table_valid": bool(table.ok),
        "solution_table_sha256": table.sha256,
        "expected_csv_sha256": profile.get("csv_sha256"),
        "evidence_reference_errors": evidence_errors,
        "evidence_references_valid": not evidence_errors,
        "manifest": manifest,
        "table_errors": table.errors,
    }


def _tensor_bytes_hash(t) -> str:
    import torch

    return hashlib.sha256(
        t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def vae_operator_selftest() -> dict:
    """Strict physical Conv3D->Conv2D check on the real ComfyUI class.

    Legal geometry: CausalConv3d with temporal kernel 3, padding (1,1,1) is
    converted by upstream to self.padding=(0,1,1) and self._padding=2.  For an
    input with T=1 the causal fast path truncates the weight to its last
    temporal tap, so the effective temporal kernel is exactly 1.
    """
    receipt_path = os.environ.get("QIR21_VAE_SELFTEST_RECEIPT")
    detail: dict = {
        "status": "NOT_RUN",
        "geometry": {},
        "stock": {},
        "candidate": {},
        "rollback": {},
        "fallbacks": {},
        "source": "ComfyUI comfy.ldm.wan.vae.CausalConv3d at pinned commit",
    }
    try:
        comfy_dir = os.environ.get("QIR21_COMFYUI_DIR")
        if comfy_dir and comfy_dir not in sys.path:
            sys.path.insert(0, comfy_dir)
        import comfy.ops  # noqa: F401
        import torch
        from comfy.ldm.wan.vae import CausalConv3d
    except Exception as exc:  # noqa: BLE001
        detail.update(status="NOT_RUN", reason=f"ComfyUI not importable: {exc}")
        if receipt_path:
            Path(receipt_path).write_text(json.dumps(detail, indent=1) + "\n")
        return detail

    torch.manual_seed(2026)

    def init_module(mod):
        # comfy.ops.disable_weight_init intentionally leaves parameters
        # uninitialised; the old self-test used that garbage memory.
        with torch.no_grad():
            mod.weight.uniform_(-0.1, 0.1)
            if mod.bias is not None:
                mod.bias.zero_()
        return mod

    m = CausalConv3d(8, 8, (3, 3, 3), padding=(1, 1, 1))
    m = init_module(m.to("cuda", torch.bfloat16).eval())
    x = torch.randn((1, 8, 1, 16, 16), device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        stock = m(x).clone()
        stock_again = m(x).clone()
    torch.cuda.synchronize()
    detail["geometry"] = {
        "input_shape": list(x.shape),
        "weight_shape": list(m.weight.shape),
        "effective_padding": list(m.padding),
        "causal_padding": int(m._padding),
        "effective_temporal_taps_on_fast_path": 1,
        "dtype": "torch.bfloat16",
        "eval": not m.training,
        "inference_mode": True,
    }
    detail["stock"] = {
        "hash": _tensor_bytes_hash(stock),
        "again_hash": _tensor_bytes_hash(stock_again),
        "repeatable": bool(torch.equal(stock, stock_again)),
        "finite": bool(torch.isfinite(stock).all().item()),
    }
    if not (
        _tensor_bytes_hash(stock) == _tensor_bytes_hash(stock_again)
        and bool(torch.isfinite(stock).all().item())
    ):
        detail["status"] = "NOT_QUALIFIED"
        detail["reason"] = "stock_not_repeatable_or_nonfinite"
        if receipt_path:
            Path(receipt_path).write_text(json.dumps(detail, indent=1) + "\n")
        return detail

    def run_direct(module, inp, weight, bias, autopad="causal_zero"):
        with torch.inference_mode():
            return module._conv_forward(inp, weight, bias, autopad=autopad)

    # Build fallback fixtures and their true upstream references *before* the
    # patch is installed.  A rejected geometry must reproduce the original
    # Conv3D function byte for byte, not a hand-written approximation.
    orig_conv_forward = comfy.ops.disable_weight_init.Conv3d._conv_forward
    t2_module = init_module(comfy.ops.disable_weight_init.Conv3d(
        8, 8, (1, 3, 3), padding=(0, 1, 1)
    ).to("cuda", torch.bfloat16).eval())
    pad_module = init_module(comfy.ops.disable_weight_init.Conv3d(
        8, 8, (1, 3, 3), padding=(1, 1, 1)
    ).to("cuda", torch.bfloat16).eval())
    mode_module = init_module(comfy.ops.disable_weight_init.Conv3d(
        8, 8, (1, 3, 3), padding=(0, 1, 1), padding_mode="replicate"
    ).to("cuda", torch.bfloat16).eval())
    x2 = torch.randn((1, 8, 2, 16, 16), device="cuda", dtype=torch.bfloat16)
    fixtures = {}
    with torch.inference_mode():
        for name, module, inp in (
            ("t2", t2_module, x2),
            ("padding", pad_module, x),
            ("padding_mode", mode_module, x),
        ):
            ref = orig_conv_forward(module, inp, module.weight, module.bias,
                                    autopad="causal_zero").clone()
            fixtures[name] = {
                "module": module,
                "input": inp,
                "ref": ref,
                "ref_hash": _tensor_bytes_hash(ref),
            }

    old_receipt = os.environ.get("QIR21_VAE_RECEIPT")
    import tempfile

    fd, rpath = tempfile.mkstemp(prefix="qir21-vae-receipt-", suffix=".jsonl")
    os.close(fd)
    os.environ["QIR21_VAE_RECEIPT"] = rpath
    st = vae_dispatch.enable_vae_conv2d("on")
    if not st.enabled:
        os.environ.pop("QIR21_VAE_RECEIPT", None)
        if old_receipt:
            os.environ["QIR21_VAE_RECEIPT"] = old_receipt
        detail.update(status="NOT_ACTIVE", code=st.reason_code, reason=st.reason)
        if receipt_path:
            Path(receipt_path).write_text(json.dumps(detail, indent=1) + "\n")
        return detail
    hits_before = st.conv2d_hits
    fallback_before = st.fallback_conv3d
    candidate = None
    fallback_results = {}
    try:
        with torch.inference_mode():
            candidate = m(x).clone()
            for name, fx in fixtures.items():
                got = run_direct(fx["module"], fx["input"],
                                 fx["module"].weight, fx["module"].bias)
                fallback_results[name] = {
                    "hash": _tensor_bytes_hash(got),
                    "ref_hash": fx["ref_hash"],
                    "bitwise": _tensor_bytes_hash(got) == fx["ref_hash"],
                    "finite": bool(torch.isfinite(got).all().item()),
                }
        torch.cuda.synchronize()
        hits = st.conv2d_hits - hits_before
        fallbacks = st.fallback_conv3d - fallback_before
    finally:
        with torch.inference_mode():
            rolled = m(x).clone()
        vae_dispatch.uninstall()
        os.environ.pop("QIR21_VAE_RECEIPT", None)
        if old_receipt:
            os.environ["QIR21_VAE_RECEIPT"] = old_receipt
        try:
            receipts = Path(rpath).read_text().splitlines()
        except OSError:
            receipts = []
        try:
            os.unlink(rpath)
        except OSError:
            pass
        detail["receipts"] = [json.loads(r) for r in receipts if r.strip()][:40]
        detail["receipts_sha256"] = hashlib.sha256(
            "\n".join(receipts).encode()).hexdigest() if receipts else None

    eq = candidate is not None and torch.equal(stock, candidate)
    hash_eq = (
        _tensor_bytes_hash(stock) == _tensor_bytes_hash(candidate)
        if candidate is not None
        else False
    )
    finite = bool(torch.isfinite(candidate).all().item()) if candidate is not None else False
    rollback_eq = bool(torch.equal(stock, rolled))
    fallback_t2_ok = bool(fallback_results.get("t2", {}).get("bitwise"))
    fallback_pad_ok = bool(fallback_results.get("padding", {}).get("bitwise"))
    fallback_mode_ok = bool(fallback_results.get("padding_mode", {}).get("bitwise"))
    qualified = (
        eq and hash_eq and finite and hits > 0 and fallbacks >= 3
        and fallback_t2_ok and fallback_pad_ok and fallback_mode_ok
        and rollback_eq and not vae_dispatch.status().enabled
    )
    diff = (stock.float() - candidate.float()).abs() if candidate is not None else None
    detail.update(
        status="PASS_BITWISE" if qualified else "NOT_QUALIFIED",
        bitwise=eq,
        raw_byte_equal=hash_eq,
        finite=finite,
        max_abs=float(diff.max()) if diff is not None else None,
        mean_abs=float(diff.mean()) if diff is not None else None,
        dispatch_hits=hits,
        dispatch_fallbacks=fallbacks,
        fallback_t2_ok=fallback_t2_ok,
        fallback_padding_ok=fallback_pad_ok,
        fallback_padding_mode_ok=fallback_mode_ok,
        fallback_detail=fallback_results,
        rollback_bitwise=rollback_eq,
        stock_hash=_tensor_bytes_hash(stock),
        candidate_hash=_tensor_bytes_hash(candidate) if candidate is not None else None,
    )
    if receipt_path:
        Path(receipt_path).write_text(json.dumps(detail, indent=1) + "\n")
    return detail


def runtime_checks(receipt: dict, failures: list[str], need_vae: bool,
                   need_dispatch: bool) -> None:
    platform = detect_platform()
    receipt["platform"] = platform
    receipt["status"]["runtime_available"] = bool(platform.get("hip"))
    receipt["status"]["gpu_detected"] = bool(platform.get("gfx"))
    profile = json.loads((ROOT / "configs" / "w7900_linux_qir21.json").read_text())
    from src.hardware_detection import match_profile

    hw_ok, hw_why = match_profile(platform, profile)
    receipt["status"]["hardware_profile_matched"] = hw_ok
    receipt["status"]["software_profile_matched"] = hw_ok
    receipt["profile_reason"] = hw_why
    if not hw_ok:
        failures.append("profile")
        return
    receipt["checks"]["state_before"] = runtime_state.probe(probe_manager=True).to_dict()
    st = gemm_dispatch.enable_exact_gemm(mode="on")
    receipt["checks"]["gemm"] = st.to_dict()
    receipt["status"]["guard_passed"] = st.preflight.get("ok") if st.preflight else False
    receipt["status"]["feature_enabled"] = bool(st.enabled)
    if not st.enabled:
        failures.append(f"gemm:{st.reason_code}")
        return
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
    bitwise_ok = bool(st.selftest.get("bitwise", {}).get("ok", False))
    checks = st.selftest.get("bitwise", {}).get("checks", {})
    receipt["checks"]["actual_dispatch"] = {
        "table_selftest_bitwise": checks.get("qualified_4096x4096x4096", {}).get("bitwise"),
        "unknown_shape_stock_bitwise": checks.get("unknown_12345x37x37", {}).get("bitwise"),
        "y_hash": tensor_hash(y),
    }
    receipt["status"]["numerical_selftest_passed"] = bitwise_ok
    table = st.selftest.get("table_verification", {})
    receipt["status"]["solution_table_loaded"] = bool(
        table.get("loaded_entries") == st.entries
        and st.entries > 0
        and table.get("extra") == 0
        and table.get("missing") == 0
        and not table.get("mismatched")
    )
    if not receipt["status"]["solution_table_loaded"]:
        failures.append("gemm:table_not_verified")
    # Table loading and matching tensors cannot distinguish Stock from Fast Path.
    receipt["status"]["actual_gemm_dispatch_verified"] = None
    receipt["checks"]["actual_dispatch"]["status"] = "NOT_OBSERVED_NEEDS_TRACE"
    if not bitwise_ok:
        failures.append("gemm:selftest")
    rb = gemm_dispatch.rollback("health_check")
    import torch.cuda.tunable as tunable

    receipt["checks"]["rollback"] = {
        "state": rb.state,
        "enabled_after": bool(tunable.is_enabled()),
        "restart_required_for_pristine_state": rb.process_tainted,
    }
    if receipt["checks"]["rollback"]["enabled_after"]:
        failures.append("gemm:rollback_still_enabled")
    if need_dispatch:
        oracle = dispatch_oracle.run_physical_probe()
        receipt["checks"]["dispatch_oracle"] = oracle
        verified = oracle.get("status") == "ESTABLISHED"
        receipt["status"]["actual_gemm_dispatch_verified"] = verified
        receipt["checks"]["actual_dispatch"]["status"] = oracle.get("status")
        receipt["checks"]["actual_dispatch"]["reason"] = oracle.get("reason")
        if not verified:
            failures.append("gemm:actual_dispatch_not_established")
    if need_vae:
        try:
            vae = vae_operator_selftest()
        except Exception as exc:  # noqa: BLE001
            vae = {"status": "NOT_QUALIFIED",
                   "reason": f"{type(exc).__name__}: {exc}"}
        receipt["checks"]["vae_operator"] = vae
        receipt["status"]["actual_vae_dispatch_verified"] = (
            vae.get("status") == "PASS_BITWISE" and vae.get("dispatch_hits", 0) > 0
        )
        if vae.get("status") != "PASS_BITWISE":
            failures.append("vae_operator")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        default="runtime",
        choices=["package", "preflight", "runtime", "physical", "on", "off",
                 "dispatch_probe"],
    )
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-vae", action="store_true")
    args = ap.parse_args()
    mode = {"on": "runtime", "off": "off"}.get(args.mode, args.mode)
    if mode == "dispatch_probe":
        try:
            payload = dispatch_oracle.probe_payload(
                os.environ.get("QIR_ORACLE_TAG", "")
            )
            ok = payload.get("status") == "PROBE_COMPLETE"
        except Exception as exc:  # noqa: BLE001
            payload = {"status": "PROBE_EXCEPTION",
                       "error": f"{type(exc).__name__}: {exc}"}
            ok = False
        out = json.dumps(payload, indent=1, sort_keys=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(out + "\n")
        print(out)
        return 0 if ok else 9
    failures: list[str] = []
    receipt = {
        "mission": "QIR-KERNEL-2.1",
        "ts": round(time.time(), 3),
        "package": str(ROOT),
        "python": sys.version.split()[0],
        "mode": mode,
        "status": {
            "package_installed": False,
            "package_integrity_valid": False,
            "runtime_available": False,
            "gpu_detected": False,
            "hardware_profile_matched": False,
            "software_profile_matched": False,
            "solution_table_valid": False,
            "guard_passed": False,
            "feature_enabled": False,
            "actual_gemm_dispatch_verified": None,
            "numerical_selftest_passed": None,
            "solution_table_loaded": None,
            "actual_vae_dispatch_verified": False,
            "worker_healthy": None,
            "product_qualified": False,
            "product_admission": "PRODUCT_ADMISSION_NOT_ESTABLISHED",
        },
        "checks": {},
    }
    try:
        package = package_check()
    except Exception as exc:  # noqa: BLE001
        package = {
            "package_installed": False, "package_integrity_valid": False,
            "solution_table_valid": False, "evidence_references_valid": False,
            "error": str(exc),
        }
    receipt["checks"]["package"] = package
    receipt["status"]["package_installed"] = package["package_installed"]
    receipt["status"]["package_integrity_valid"] = package["package_integrity_valid"]
    receipt["status"]["solution_table_valid"] = package["solution_table_valid"]
    if not package["package_integrity_valid"]:
        failures.append("package_integrity")
    if not package["solution_table_valid"]:
        failures.append("solution_table")
    if not package["evidence_references_valid"]:
        failures.append("evidence_references")

    if mode == "package":
        required = ["package_integrity", "solution_table", "evidence_references"]
        ok = not any(f in failures for f in required)
        receipt["result"] = "PASS" if ok else "FAIL"
        receipt["failures"] = failures
        out = json.dumps(receipt, indent=1, sort_keys=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(out + "\n")
        print(out)
        return 0 if ok else 5

    if mode == "off":
        snap = runtime_state.probe(probe_manager=True)
        state = snap.to_dict()
        state["forced_stock_impossible"] = runtime_state.forced_stock_impossible(snap)
        receipt["checks"]["state"] = state
        if snap.enabled:
            failures.append("runtime_tunableop_still_enabled")
        # PyTorch's tuning flag defaults to on even when TunableOp is disabled;
        # with TunableOp off it cannot execute. Report it, do not fail on it.
        if state["forced_stock_impossible"]:
            failures.append("PYTORCH_TUNABLEOP_ENABLED_forces_stock_override")
        if snap.result_count:
            failures.append("runtime_has_loaded_tunableop_results")
        if snap.errors:
            failures.append("runtime_state_probe_error")
        receipt["status"]["runtime_available"] = bool(snap.tunable_available)
        receipt["status"]["actual_gemm_dispatch_verified"] = None
        receipt["checks"]["stock_semantics"] = {
            "enabled": snap.enabled,
            "tuning_enabled": snap.tuning_enabled,
            "result_count": snap.result_count,
            "forced_env": state["forced_stock_impossible"],
            "cache_conflicts": snap.cache_conflicts,
            "note": "OFF passes only when the live process has no active "
                    "TunableOp state; cached files are reported as conflicts.",
        }
        receipt["result"] = "PASS" if not failures else "FAIL"
        receipt["failures"] = failures
        out = json.dumps(receipt, indent=1, sort_keys=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(out + "\n")
        print(out)
        return 0 if not failures else 7

    if mode == "preflight":
        try:
            from src import runtime_guards

            pf = runtime_guards.preflight(
                profile_path=ROOT / "configs" / "w7900_linux_qir21.json",
                csv_path=ROOT / "configs" / "gemm_exact_w7900_linux.csv",
                qualified_shapes_path=ROOT / "configs" / "qualified_shapes.json",
            )
            receipt["checks"]["preflight"] = pf.to_dict(include_table=False)
            receipt["status"]["guard_passed"] = bool(pf.ok)
            receipt["status"]["runtime_available"] = pf.platform is not None
            receipt["status"]["gpu_detected"] = bool(pf.platform and pf.platform.get("gfx"))
            if not pf.ok:
                failures.append("preflight")
        except Exception as exc:  # noqa: BLE001
            receipt["checks"]["preflight"] = {"error": str(exc)}
            failures.append("preflight_exception")
        receipt["result"] = "PASS" if not failures else "FAIL"
        receipt["failures"] = failures
        out = json.dumps(receipt, indent=1, sort_keys=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(out + "\n")
        print(out)
        return 0 if not failures else 6

    try:
        if failures:
            raise RuntimeError("package validation failed; activation refused")
        runtime_checks(
            receipt, failures,
            need_vae=(mode == "physical" and not args.skip_vae),
            need_dispatch=(mode == "physical"),
        )
    except Exception as exc:  # noqa: BLE001
        receipt["runtime_error"] = str(exc)
        failures.append("runtime_exception")
    if mode == "physical" and args.skip_vae:
        failures.append("physical_requires_vae")
    if mode == "physical" and receipt["status"]["actual_gemm_dispatch_verified"] is not True:
        failures.append("physical_requires_actual_gemm_dispatch_trace")
    receipt["result"] = "PASS" if not failures else "FAIL"
    receipt["failures"] = failures
    out = json.dumps(receipt, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(out + "\n")
    print(out)
    return 0 if not failures else (8 if mode == "physical" else 7)


if __name__ == "__main__":
    raise SystemExit(main())
