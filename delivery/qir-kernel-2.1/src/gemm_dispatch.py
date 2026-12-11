"""Fail-closed exact-BF16 GEMM dispatch for Qwen-Image 2.1 on ROCm.

The qualified W7900 solution table is loaded through PyTorch TunableOp with
tuning disabled.  It is used only as a lookup table:

* unknown shapes keep the stock PyTorch GEMM path (TunableOp reports no result
  and calls its registered ``Default`` implementation);
* every guard runs before any global TunableOp state is modified;
* a failed activation disables TunableOp again and marks the process TAINTED;
  guaranteed clean fallback requires a fresh worker because PyTorch exposes no
  API to clear already-loaded results.

Default policy is OFF.  ``QIR21_EXACT_GEMM=on|auto`` activates only when all
four guard layers pass; ``off`` never touches TunableOp.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import runtime_guards, runtime_state
from .hardware_detection import fingerprint

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DEFAULT_PROFILE = "w7900_linux_qir21.json"
DEFAULT_CSV = "gemm_exact_w7900_linux.csv"
QUALIFIED_SHAPES = "qualified_shapes.json"

STATE_DISABLED = "DISABLED"
STATE_PREFLIGHT = "PREFLIGHT"
STATE_VALIDATED = "VALIDATED"
STATE_ACTIVATING = "ACTIVATING"
STATE_ACTIVE = "ACTIVE"
STATE_FAILURE = "FAILURE"
STATE_ROLLED_BACK = "ROLLED_BACK"
STATE_SAFE_FALLBACK = "SAFE_FALLBACK"
STATE_TAINTED = "TAINTED"
STATE_RESTART_REQUIRED = "RESTART_REQUIRED"


@dataclass
class DispatchStatus:
    state: str = STATE_DISABLED
    enabled: bool = False
    reason_code: str = "FLAG_OFF"
    reason: str = "QIR21_EXACT_GEMM is off"
    mode: str = "off"
    profile_id: str | None = None
    csv_path: str | None = None
    csv_sha256: str | None = None
    entries: int = 0
    fingerprint: str | None = None
    platform: dict = field(default_factory=dict)
    preflight: dict | None = None
    timings_s: dict = field(default_factory=dict)
    selftest: dict = field(default_factory=dict)
    process_tainted: bool = False
    global_state_mutated: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


_STATUS: DispatchStatus = DispatchStatus()


def _flag() -> str:
    return os.environ.get("QIR21_EXACT_GEMM", "off").strip().lower()


def _norm_mode(mode: str | None) -> str:
    mode = (mode or _flag()).strip().lower()
    if mode in ("0", "off", "false", "no", "disabled"):
        return "off"
    if mode in ("1", "on", "true", "yes", "enabled", "auto"):
        return "on" if mode not in ("auto",) else "auto"
    return mode


def status() -> DispatchStatus:
    return _STATUS


def _set_disabled(mode: str, code: str, reason: str) -> DispatchStatus:
    global _STATUS
    if _STATUS.enabled:
        _STATUS = DispatchStatus(
            state=STATE_DISABLED,
            mode=mode,
            reason_code=code,
            reason=reason,
            process_tainted=_STATUS.process_tainted,
            global_state_mutated=_STATUS.global_state_mutated,
        )
    else:
        _STATUS.state = STATE_DISABLED
        _STATUS.enabled = False
        _STATUS.reason_code = code
        _STATUS.reason = reason
        _STATUS.mode = mode
    return _STATUS


def _hash_bytes(t) -> str:
    import torch

    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def _selftest_references() -> dict:
    """Compute stock references BEFORE TunableOp is enabled."""
    import torch

    out = {}
    g = torch.Generator(device="cuda").manual_seed(20261208)
    x = torch.randn((4096, 4096), device="cuda", dtype=torch.float32, generator=g).to(
        torch.bfloat16
    )
    w = torch.randn((4096, 4096), device="cuda", dtype=torch.float32, generator=g).to(
        torch.bfloat16
    )
    y = torch.mm(x, w.t())
    out["qualified_4096x4096x4096"] = {
        "hash": _hash_bytes(y),
        "x": x,
        "w": w,
        "ref": y.clone(),
    }
    x2 = torch.randn((12345, 37), device="cuda", dtype=torch.float32, generator=g).to(
        torch.bfloat16
    )
    w2 = torch.randn((37, 37), device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)
    y2 = torch.mm(x2, w2.t())
    out["unknown_12345x37x37"] = {"hash": _hash_bytes(y2), "x": x2, "w": w2, "ref": y2.clone()}
    torch.cuda.synchronize()
    return out


def _selftest_compare(refs: dict) -> dict:
    import torch

    out = {"ok": True, "checks": {}}
    for name, blob in refs.items():
        y = torch.mm(blob["x"], blob["w"].t())
        torch.cuda.synchronize()
        got = _hash_bytes(y)
        equal = bool(torch.equal(y, blob["ref"])) and got == blob["hash"]
        equal = equal and bool(torch.isfinite(y).all().item())
        out["checks"][name] = {"bitwise": equal, "hash": got, "ref_hash": blob["hash"]}
        if not equal:
            out["ok"] = False
    for blob in refs.values():
        blob.pop("x", None)
        blob.pop("w", None)
        blob.pop("ref", None)
    torch.cuda.empty_cache()
    return out


def _free_refs(refs: dict) -> None:
    for blob in refs.values():
        blob.clear()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _verify_loaded(csv_path: Path) -> tuple[bool, str, dict]:
    import torch.cuda.tunable as tunable

    rows = tunable.get_results()
    loaded = {(str(a), str(b)): str(c) for a, b, c, _ in rows}
    from .solution_table import parse_table

    parsed = parse_table(csv_path, require_terminating_newline=False)
    expected = {r.key: r.solution for r in parsed.rows}
    extra = {k: v for k, v in loaded.items() if k not in expected}
    missing = {k: v for k, v in expected.items() if k not in loaded}
    mismatched = {k: (loaded[k], v) for k, v in expected.items() if k in loaded and loaded[k] != v}
    ok = not extra and not missing and not mismatched
    detail = {
        "loaded_entries": len(loaded),
        "expected_entries": len(expected),
        "extra": len(extra),
        "missing": len(missing),
        "mismatched": mismatched,
    }
    return ok, "OK_LOADED_TABLE_EXACT" if ok else "LOADED_TABLE_DIVERGED", detail


def _rollback(mode: str, code: str, reason: str, tainted: bool, mutated: bool) -> DispatchStatus:
    global _STATUS
    try:
        import torch.cuda.tunable as tunable

        tunable.enable(False)
        tunable.tuning_enable(False)
        still_enabled = bool(tunable.is_enabled())
        tuning = bool(tunable.tuning_is_enabled())
    except Exception:  # noqa: BLE001
        still_enabled = True
        tuning = True
    _STATUS.state = STATE_TAINTED if tainted else STATE_ROLLED_BACK
    if not still_enabled:
        _STATUS.state = STATE_TAINTED if tainted else STATE_SAFE_FALLBACK
    _STATUS.enabled = False
    _STATUS.reason_code = code
    _STATUS.reason = f"{reason}; tunableop_enabled={still_enabled} tuning_enabled={tuning}; " + (
        "loaded results remain in the process - restart the worker for a pristine state"
        if mutated
        else "no results were loaded by this activation"
    )
    _STATUS.mode = mode
    _STATUS.process_tainted = tainted
    _STATUS.global_state_mutated = mutated
    _STATUS.timings_s["rollback_at"] = time.time()
    return _STATUS


def enable_exact_gemm(
    mode: str | None = None,
    profile_name: str = DEFAULT_PROFILE,
    csv_name: str = DEFAULT_CSV,
    config_dir: Path | None = None,
    selftest: bool = True,
) -> DispatchStatus:
    global _STATUS
    mode_n = _norm_mode(mode)
    cfg = Path(config_dir) if config_dir else CONFIG_DIR
    with runtime_state.activation_lock():
        if mode_n == "off":
            if _STATUS.global_state_mutated or _STATUS.process_tainted:
                st = _rollback("off", "RESTART_REQUIRED", "retire this worker", True, True)
                st.state = STATE_RESTART_REQUIRED
                return st
            return _set_disabled("off", "FLAG_OFF", "QIR21_EXACT_GEMM is off")
        if mode_n not in ("on", "auto"):
            raise ValueError("invalid GEMM activation mode")
        if _STATUS.enabled and _STATUS.mode == mode_n and not _STATUS.process_tainted:
            _STATUS.reason_code = "ALREADY_ACTIVE_IDEMPOTENT"
            return _STATUS
        if _STATUS.process_tainted:
            _STATUS.state = STATE_TAINTED
            _STATUS.enabled = False
            _STATUS.reason_code = "PROCESS_TAINTED"
            _STATUS.reason = "a previous activation modified process state; restart the worker"
            return _STATUS

        _STATUS = DispatchStatus(
            state=STATE_PREFLIGHT, mode=mode_n, reason_code="PREFLIGHT_RUNNING"
        )
        t0 = time.perf_counter()
        pf = runtime_guards.preflight(
            profile_path=cfg / profile_name,
            csv_path=cfg / csv_name,
            qualified_shapes_path=cfg / QUALIFIED_SHAPES,
            probe_manager=True,
        )
        _STATUS.preflight = pf.to_dict()
        _STATUS.timings_s["preflight"] = round(time.perf_counter() - t0, 6)
        _STATUS.platform = pf.platform or {}
        if pf.profile:
            _STATUS.profile_id = pf.profile.get("profile_id")
        if pf.table:
            _STATUS.csv_path = str(cfg / csv_name)
            _STATUS.csv_sha256 = pf.table.sha256
            _STATUS.entries = len(pf.table.rows)
        if pf.platform:
            _STATUS.fingerprint = fingerprint(pf.platform)
        if not pf.ok:
            return _set_disabled(mode_n, "PREFLIGHT_REJECTED", f"blocked: {pf.blocked_codes()}")
        _STATUS.state = STATE_VALIDATED

        if mode_n == "auto" and not (pf.profile or {}).get("auto_enable_allowed", False):
            return _set_disabled(
                mode_n,
                "AUTO_NOT_APPROVED",
                "auto activation is not approved for this profile; use QIR21_EXACT_GEMM=on",
            )

        refs = _selftest_references() if selftest else {}
        _STATUS.state = STATE_ACTIVATING
        mutated = False
        try:
            import torch.cuda.tunable as tunable

            csv_path = cfg / csv_name
            # Treat even the first attempted mutation as potentially irreversible.
            mutated = True
            tunable.tuning_enable(False)
            tunable.enable(True)
            tunable.set_filename(str(csv_path))
            t1 = time.perf_counter()
            loaded = bool(tunable.read_file(str(csv_path)))
            _STATUS.timings_s["csv_load"] = round(time.perf_counter() - t1, 6)
            mutated = True
            if not loaded:
                _free_refs(refs)
                _STATUS.global_state_mutated = True
                return _rollback(
                    mode_n,
                    "CSV_REJECTED_BY_TUNABLEOP",
                    "tunable.read_file returned false (validator or parse rejection)",
                    tainted=True,
                    mutated=True,
                )
            if not tunable.is_enabled() or tunable.tuning_is_enabled():
                _free_refs(refs)
                return _rollback(
                    mode_n,
                    "TUNING_STATE_UNEXPECTED",
                    f"enabled={tunable.is_enabled()} tuning={tunable.tuning_is_enabled()}",
                    tainted=True,
                    mutated=True,
                )
            ok, code, detail = _verify_loaded(csv_path)
            if not ok:
                _free_refs(refs)
                _STATUS.selftest = {"table_verification": detail}
                return _rollback(mode_n, code, "loaded table differs from CSV", True, True)
            _STATUS.selftest["table_verification"] = detail
            if selftest:
                t2 = time.perf_counter()
                st = _selftest_compare(refs)
                _STATUS.timings_s["selftest"] = round(time.perf_counter() - t2, 6)
                _STATUS.selftest["bitwise"] = st
                if not st["ok"]:
                    return _rollback(
                        mode_n,
                        "SELFTEST_BITWISE_FAILED",
                        "qualified or unknown-shape GEMM changed bits after activation",
                        tainted=True,
                        mutated=True,
                    )
            _STATUS.state = STATE_ACTIVE
            _STATUS.enabled = True
            _STATUS.reason_code = "OK_ACTIVE"
            _STATUS.reason = (
                "exact GEMM lookup table active; tuning disabled; unknown shapes use stock PyTorch"
            )
            _STATUS.global_state_mutated = True
            _STATUS.timings_s["activation"] = round(time.perf_counter() - t0, 6)
            return _STATUS
        except Exception as exc:  # noqa: BLE001
            _free_refs(refs)
            return _rollback(
                mode_n,
                "ACTIVATION_EXCEPTION",
                f"{type(exc).__name__}: {exc}",
                tainted=mutated,
                mutated=mutated,
            )


def rollback(reason: str = "operator request") -> DispatchStatus:
    global _STATUS
    with runtime_state.activation_lock():
        return _rollback(
            _STATUS.mode,
            "ROLLED_BACK",
            reason,
            tainted=_STATUS.global_state_mutated,
            mutated=_STATUS.global_state_mutated,
        )


def auto_activate() -> DispatchStatus:
    """Called by the ComfyUI adapter; default OFF unless env explicitly set."""
    mode = _flag()
    if mode in ("0", "off", "false", "no", "disabled", ""):
        return enable_exact_gemm(mode="off")
    return enable_exact_gemm(mode=mode)


def dispatch_guard() -> runtime_guards.GuardResult:
    return runtime_guards.cheap_dispatch_guard()
