"""Activation planning and execution (R01.2).

Activation is a *state machine*, not a file write.  The planner separates:

* configuration validation (is there an admitted solution for the full signature?)
* environment identity (is the SDK the delivery target?)
* policy admission (is the profile admitted at all?)
* runtime implementation (does a runtime exist that can apply it?)

This build has no runtime implementation, so the planner returns
``ACTIVATION_NOT_IMPLEMENTED`` and the state can reach ``CONFIG_VALIDATED`` at
most.  It never writes ``ACTIVE`` and never claims that stock was restored by a
rollback unless restore evidence was supplied.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import PRODUCT_ADMISSION
from .identity import evaluate_identity, probe_sdk_identity
from .solutions import load_solution_table, table_summary
from .state import (
    RUNTIME_IMPLEMENTATION_AVAILABLE,
    RuntimeStateError,
    load_state,
    now_iso,
    save_state,
    transition,
)

SCHEMA = "qir-xtx-activation/2"

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES_PATH = PACKAGE_ROOT / "configs" / "profiles.json"

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_NOT_ADMITTED = 3
EXIT_MISSING_ENABLE = 4
EXIT_IDENTITY = 5
EXIT_ILLEGAL_TRANSITION = 6
EXIT_ACTIVATION_NOT_IMPLEMENTED = 10

NOTE_NOT_LIVE = (
    "No optimization is live. A state file records validated configuration only; "
    "it does not prove that any kernel was dispatched."
)


def load_profile_registry(path: Path | None = None) -> dict:
    path = Path(path) if path is not None else DEFAULT_PROFILES_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeStateError("PROFILE_REGISTRY_UNREADABLE",
                                "profile registry cannot be read",
                                {"path": str(path), "error": str(exc)}) from exc
    if not isinstance(data.get("profiles"), dict):
        raise RuntimeStateError("PROFILE_REGISTRY_INVALID", "profile registry has no profiles object",
                                {"path": str(path)})
    return data


def _base_payload(status: str, exit_code: int, profile: str | None,
                  state_before: str, state_after: str) -> dict:
    return {
        "schema": SCHEMA,
        "status": status,
        "exit_code": exit_code,
        "profile": profile,
        "product_admission": PRODUCT_ADMISSION,
        "state_before": state_before,
        "state_after": state_after,
        "state_written": state_before != state_after,
        "activation_implemented": False,
        "claims": None,
        "reasons": [],
        "note": NOTE_NOT_LIVE,
    }


def plan_activation(profile: str | None, table: dict, identity_eval: dict,
                    state_before: str = "OFF", registry: dict | None = None,
                    runtime_available: bool = RUNTIME_IMPLEMENTATION_AVAILABLE) -> dict:
    """Decide what activation may claim, without touching the filesystem."""
    registry = registry if registry is not None else load_profile_registry()
    profiles = registry.get("profiles", {})
    summary = table_summary(table)

    def fail(status: str, code: int) -> dict:
        payload = _base_payload(status, code, profile, state_before, state_before)
        payload["reasons"] = [{"code": status}]
        payload["solution_table"] = {k: summary[k] for k in
                                     ("status", "entries", "admitted_entries")}
        return payload

    if not profile or profile not in profiles:
        payload = fail("PROFILE_UNKNOWN", EXIT_USAGE)
        payload["known_profiles"] = sorted(profiles)
        return payload

    if summary["admitted_entries"] == 0:
        payload = fail("NO_ADMITTED_SOLUTION", EXIT_NOT_ADMITTED)
        payload["solution_table"] = {k: summary[k] for k in
                                     ("status", "entries", "admitted_entries")}
        payload["note"] = (
            "The solution table contains no admitted algorithm for a full GEMM signature; "
            "a non-empty table is not an admission. Stock remains active. " + NOTE_NOT_LIVE
        )
        return payload

    if identity_eval.get("status") != "SDK_IDENTITY_ESTABLISHED":
        payload = fail("SDK_IDENTITY_NOT_ESTABLISHED", EXIT_IDENTITY)
        payload["identity_rejections"] = [r["code"] for r in identity_eval.get("rejections", [])
                                          if r.get("identity_level")]
        payload["note"] = (
            "The ROCm SDK identity cannot be established, so no profile may be enabled. "
            + NOTE_NOT_LIVE
        )
        return payload

    if not identity_eval.get("accepted"):
        payload = fail("SDK_IDENTITY_NOT_ACCEPTED", EXIT_IDENTITY)
        payload["identity_rejections"] = [r["code"] for r in identity_eval.get("rejections", [])]
        payload["observed_sdk"] = (identity_eval.get("identity") or {}).get("rocm_sdk_version")
        payload["target"] = identity_eval.get("target")
        return payload

    spec = profiles.get(profile) or {}
    if state_before in ("TAINTED", "ACTIVE", "ACTUAL_DISPATCH_VERIFIED", "RESTART_REQUIRED"):
        payload = fail("ILLEGAL_TRANSITION", EXIT_ILLEGAL_TRANSITION)
        payload["state_before"] = state_before
        payload["note"] = f"state {state_before} cannot be enabled; roll back to OFF first. " + NOTE_NOT_LIVE
        return payload

    if not runtime_available:
        payload = _base_payload("ACTIVATION_NOT_IMPLEMENTED",
                                EXIT_ACTIVATION_NOT_IMPLEMENTED, profile,
                                state_before, "CONFIG_VALIDATED")
        payload["reasons"] = [{"code": "ACTIVATION_NOT_IMPLEMENTED",
                               "detail": "no runtime implementation exists in this build"}]
        payload["state_written"] = state_before != "CONFIG_VALIDATED"
        payload["config_validation"] = {
            "sdk_identity": identity_eval.get("status"),
            "admitted_entries": summary["admitted_entries"],
            "signature_keyed": True,
            "profile_admission": spec.get("admission"),
        }
        payload["note"] = (
            "Configuration, identity and signature admission passed, but there is no runtime "
            "implementation to apply a solution. Activation is not implemented; the state is "
            "CONFIG_VALIDATED at most and no optimization is live."
        )
        return payload

    if str(spec.get("admission") or "") != "ADMITTED" or str(spec.get("state") or "") == "TAINTED":
        payload = fail("PROFILE_NOT_ADMITTED", EXIT_NOT_ADMITTED)
        payload["profile_state"] = spec.get("state")
        payload["profile_admission"] = spec.get("admission")
        payload["note"] = ("The profile is not product-admitted in this research engineering candidate. "
                           + NOTE_NOT_LIVE)
        return payload

    # Unreachable in this build; kept explicit so a future runtime cannot skip verification.
    payload = _base_payload("ACTIVE", EXIT_OK, profile, state_before, "ACTIVE")
    payload["activation_implemented"] = True
    payload["note"] = "A runtime implementation exists; dispatch still requires a verified receipt."
    return payload


def _advance_to_config_validated(state_doc: dict, profile: str, evidence: dict) -> dict:
    if state_doc["state"] == "OFF":
        state_doc = transition(state_doc, "CANDIDATE", "profile named for activation",
                               {"profile": profile})
    if state_doc["state"] == "CANDIDATE":
        state_doc = transition(state_doc, "CONFIG_VALIDATED",
                               "signature admission and SDK identity validated", evidence)
    return state_doc


def run_enable(profile: str | None, solutions_path: Path | None,
               state_dir: Path, *, identity_eval: dict | None = None,
               registry: dict | None = None) -> tuple[int, dict]:
    state_path = Path(state_dir) / "state.json"
    state_doc = load_state(state_path)
    state_before = state_doc["state"]

    if identity_eval is None:
        identity_eval = evaluate_identity(probe_sdk_identity())

    if solutions_path:
        table = load_solution_table(Path(solutions_path))
    else:
        table = {"status": "NOT_CONFIGURED", "entries": [], "source": None}

    plan = plan_activation(profile, table, identity_eval, state_before=state_before,
                           registry=registry)
    exit_code = plan["exit_code"]

    if exit_code == EXIT_ACTIVATION_NOT_IMPLEMENTED:
        evidence = {
            "profile": profile,
            "sdk_identity_sha256": identity_eval.get("identity_sha256"),
            "admitted_entries": table_summary(table)["admitted_entries"],
            "runtime_available": False,
        }
        try:
            state_doc = _advance_to_config_validated(state_doc, profile, evidence)
            save_state(state_path, state_doc)
        except RuntimeStateError as exc:
            plan = _base_payload("ILLEGAL_TRANSITION", EXIT_ILLEGAL_TRANSITION, profile,
                                 state_before, state_before)
            plan["reasons"] = [{"code": exc.code, "message": exc.message, "detail": exc.detail}]
            exit_code = EXIT_ILLEGAL_TRANSITION
        else:
            plan["state_after"] = state_doc["state"]
            plan["state_written"] = state_doc["state"] != state_before
            plan["claims"] = state_doc["claims"]
    else:
        plan["claims"] = state_doc["claims"]
    plan["state_path"] = str(state_path)
    return exit_code, plan


def run_rollback(state_dir: Path, stock_restore_evidence: Path | None = None) -> tuple[int, dict]:
    state_path = Path(state_dir) / "state.json"
    state_doc = load_state(state_path)
    before = state_doc["state"]
    restore_verified = bool(stock_restore_evidence and Path(stock_restore_evidence).is_file())
    if before == "OFF":
        # Idempotent: OFF is already the safe state.  Re-saving keeps the claim
        # truthful and records the explicit rollback request.
        state_doc["claims"] = dict(state_doc["claims"])
        state_doc["claims"]["stock_restored"] = restore_verified
        state_doc.setdefault("history", []).append({
            "at": now_iso(), "from": "OFF", "to": "OFF", "reason": "rollback while already OFF",
            "evidence": {"stock_restore_verified": restore_verified},
        })
        save_state(state_path, state_doc)
        payload = _rollback_payload(before, state_doc, restore_verified, state_path)
        payload["already_off"] = True
        return EXIT_OK, payload
    try:
        state_doc = transition(
            state_doc, "OFF", "explicit rollback",
            {"stock_restore_verified": restore_verified,
             "stock_restore_evidence": str(stock_restore_evidence) if stock_restore_evidence else None},
        )
        save_state(state_path, state_doc)
    except RuntimeStateError as exc:
        payload = _base_payload("ROLLBACK_FAILED", EXIT_ILLEGAL_TRANSITION, state_doc.get("profile"),
                                before, before)
        payload["reasons"] = [{"code": exc.code, "message": exc.message, "detail": exc.detail}]
        return EXIT_ILLEGAL_TRANSITION, payload
    return EXIT_OK, _rollback_payload(before, state_doc, restore_verified, state_path)


def _rollback_payload(before: str, state_doc: dict, restore_verified: bool,
                      state_path: Path) -> dict:
    return {
        "schema": SCHEMA,
        "status": "ROLLED_BACK",
        "exit_code": EXIT_OK,
        "state_before": before,
        "state_after": "OFF",
        "state_written": True,
        "state_path": str(state_path),
        "stock_restore_verified": restore_verified,
        "claims": state_doc["claims"],
        "stock_restored": state_doc["claims"]["stock_restored"],
        "note": (
            "Rollback changed the recorded state to OFF. That is not proof that the "
            "underlying stock library path was restored: pass --stock-restore-evidence "
            "with a verified comparison artefact to claim stock_restored."
        ),
    }


def run_status(state_dir: Path) -> tuple[int, dict]:
    state_path = Path(state_dir) / "state.json"
    state_doc = load_state(state_path)
    payload = {
        "schema": SCHEMA,
        "status": "STATE_READ",
        "exit_code": EXIT_OK,
        "state": state_doc["state"],
        "profile": state_doc.get("profile"),
        "claims": state_doc["claims"],
        "claim_meanings": state_doc["claim_meanings"],
        "state_path": str(state_path),
        "product_admission": PRODUCT_ADMISSION,
        "note": NOTE_NOT_LIVE,
    }
    if state_doc["state"] == "TAINTED":
        payload["history_tail"] = (state_doc.get("history") or [])[-1:]
    return EXIT_OK, payload
