"""Runtime state machine with explicit claim semantics (R01.2).

The historical scaffold wrote ``"state": "ENABLED"`` as soon as a CSV table had
a header plus at least one row.  A non-empty table says nothing about whether an
algorithm was admitted, and a state file says nothing about what the process
actually dispatches.

States
------
``OFF``                     no optimization is requested; stock path only
``CANDIDATE``               a profile was named and a table was supplied
``CONFIG_VALIDATED``        configuration + identity + admitted table were checked
``ACTIVE``                  a runtime implementation took effect (not reachable here)
``ACTUAL_DISPATCH_VERIFIED`` the runtime proved optimized dispatch (not reachable here)
``RESTART_REQUIRED``        configuration changed but the process must restart
``TAINTED``                 state cannot be trusted; only rollback is allowed

Only the first three plus ``RESTART_REQUIRED``/``TAINTED`` can be reached in this
build because there is no runtime implementation.  ``transition(..., ACTIVE)``
raises ``ACTIVATION_NOT_IMPLEMENTED``.
"""

from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from .errors import GuardError
from . import PRODUCT_ADMISSION

SCHEMA = "qir-xtx-runtime-state/2"
LAYER = "runtime_state"

STATES = (
    "OFF",
    "CANDIDATE",
    "CONFIG_VALIDATED",
    "ACTIVE",
    "ACTUAL_DISPATCH_VERIFIED",
    "RESTART_REQUIRED",
    "TAINTED",
)

INITIAL_STATE = "OFF"

ALLOWED_TRANSITIONS = {
    "OFF": ("CANDIDATE",),
    "CANDIDATE": ("OFF", "CONFIG_VALIDATED", "TAINTED"),
    "CONFIG_VALIDATED": ("OFF", "ACTIVE", "RESTART_REQUIRED", "TAINTED"),
    "ACTIVE": ("OFF", "ACTUAL_DISPATCH_VERIFIED", "RESTART_REQUIRED", "TAINTED"),
    "ACTUAL_DISPATCH_VERIFIED": ("OFF", "TAINTED"),
    "RESTART_REQUIRED": ("OFF", "TAINTED"),
    "TAINTED": ("OFF",),
}

CLAIM_KEYS = ("optimization_live", "dispatch_verified", "config_validated",
              "stock_restored", "activation_implemented")

CLAIMS_BY_STATE = {
    "OFF": {"optimization_live": False, "dispatch_verified": False,
            "config_validated": False, "stock_restored": False,
            "activation_implemented": False},
    "CANDIDATE": {"optimization_live": False, "dispatch_verified": False,
                  "config_validated": False, "stock_restored": False,
                  "activation_implemented": False},
    "CONFIG_VALIDATED": {"optimization_live": False, "dispatch_verified": False,
                         "config_validated": True, "stock_restored": False,
                         "activation_implemented": False},
    "ACTIVE": {"optimization_live": True, "dispatch_verified": False,
               "config_validated": True, "stock_restored": False,
               "activation_implemented": True},
    "ACTUAL_DISPATCH_VERIFIED": {"optimization_live": True, "dispatch_verified": True,
                                 "config_validated": True, "stock_restored": False,
                                 "activation_implemented": True},
    "RESTART_REQUIRED": {"optimization_live": False, "dispatch_verified": False,
                         "config_validated": True, "stock_restored": False,
                         "activation_implemented": True},
    "TAINTED": {"optimization_live": False, "dispatch_verified": False,
                "config_validated": False, "stock_restored": False,
                "activation_implemented": False},
}

CLAIM_MEANINGS = {
    "optimization_live": "the current process is executing an admitted optimized kernel",
    "dispatch_verified": "an observed dispatch receipt matches the claimed solution",
    "config_validated": "signature table admission and SDK identity were checked",
    "stock_restored": "the underlying stock library path was re-verified after rollback",
    "activation_implemented": "a runtime implementation performed the activation",
}

#: This build contains no runtime that can apply a solution table.
RUNTIME_IMPLEMENTATION_AVAILABLE = False


class RuntimeStateError(GuardError):
    def __init__(self, code: str, message: str, detail: dict | None = None):
        super().__init__(LAYER, code, message, detail)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def new_state(profile: str | None = None) -> dict:
    return {
        "schema": SCHEMA,
        "state": INITIAL_STATE,
        "profile": profile,
        "claims": dict(CLAIMS_BY_STATE[INITIAL_STATE]),
        "claim_meanings": dict(CLAIM_MEANINGS),
        "product_admission": PRODUCT_ADMISSION,
        "history": [],
    }


def _recompute_claims(state: str, stock_restore_verified: bool = False) -> dict:
    claims = dict(CLAIMS_BY_STATE[state])
    if state == "OFF" and stock_restore_verified:
        claims["stock_restored"] = True
    return claims


def transition(state_doc: dict, target: str, reason: str, evidence: dict | None = None,
               runtime_available: bool = RUNTIME_IMPLEMENTATION_AVAILABLE) -> dict:
    """Apply one transition or raise a typed error."""
    evidence = evidence or {}
    current = state_doc.get("state")
    if target not in STATES:
        raise RuntimeStateError("UNKNOWN_STATE", f"state {target!r} is not part of the contract",
                                {"target": target, "states": list(STATES)})
    if current not in STATES:
        raise RuntimeStateError("UNKNOWN_STATE", f"current state {current!r} is not part of the contract",
                                {"current": current})
    if target not in ALLOWED_TRANSITIONS[current]:
        raise RuntimeStateError("ILLEGAL_TRANSITION",
                                f"transition {current} -> {target} is not allowed",
                                {"from": current, "to": target,
                                 "allowed": list(ALLOWED_TRANSITIONS[current])})
    if target == "ACTIVE" and not runtime_available:
        raise RuntimeStateError(
            "ACTIVATION_NOT_IMPLEMENTED",
            "no runtime implementation exists in this build; ACTIVE cannot be claimed",
            {"from": current, "note": "configuration validation is not activation"},
        )
    if target == "RESTART_REQUIRED" and not runtime_available:
        raise RuntimeStateError(
            "ACTIVATION_NOT_IMPLEMENTED",
            "RESTART_REQUIRED implies a runtime applied a configuration; none exists in this build",
            {"from": current},
        )
    if target == "ACTUAL_DISPATCH_VERIFIED":
        status = (evidence.get("dispatch") or {}).get("status")
        if status != "ACTUAL_DISPATCH_VERIFIED":
            raise RuntimeStateError(
                "DISPATCH_EVIDENCE_REQUIRED",
                "ACTUAL_DISPATCH_VERIFIED requires an observed dispatch receipt",
                {"dispatch_status": status},
            )
    if target in ("TAINTED", "RESTART_REQUIRED") and not str(reason).strip():
        raise RuntimeStateError("REASON_REQUIRED", f"{target} requires an explicit reason",
                                {"target": target})

    updated = deepcopy(state_doc)
    updated["schema"] = SCHEMA
    updated["state"] = target
    if "profile" in evidence and evidence["profile"] is not None:
        updated["profile"] = evidence["profile"]
    stock_verified = bool(evidence.get("stock_restore_verified"))
    updated["claims"] = _recompute_claims(target, stock_restore_verified=stock_verified)
    updated["claim_meanings"] = dict(CLAIM_MEANINGS)
    updated.setdefault("history", []).append({
        "at": now_iso(),
        "from": current,
        "to": target,
        "reason": reason,
        "evidence": {key: value for key, value in evidence.items()
                     if key not in ("stock_restore_verified",)},
        "stock_restore_verified": stock_verified,
    })
    return updated


def load_state(path: Path) -> dict:
    """Load ``state.json`` and enforce truthful claims.

    A legacy ``ENABLED`` state (written by the old scaffold) is ambiguous: it
    may have meant "a CSV row exists" or "an optimization is live".  It is
    therefore loaded as ``TAINTED`` and can only be rolled back.
    """
    path = Path(path)
    if not path.is_file():
        return new_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        doc = new_state()
        doc["state"] = "TAINTED"
        doc["claims"] = _recompute_claims("TAINTED")
        doc["history"].append({"at": now_iso(), "from": None, "to": "TAINTED",
                               "reason": "STATE_FILE_UNREADABLE", "evidence": {"error": str(exc)}})
        return doc
    if not isinstance(data, dict):
        doc = new_state()
        doc["state"] = "TAINTED"
        doc["history"].append({"at": now_iso(), "from": None, "to": "TAINTED",
                               "reason": "STATE_FILE_NOT_AN_OBJECT", "evidence": {}})
        return doc

    raw_state = data.get("state")
    doc = new_state(data.get("profile"))
    if raw_state == "ENABLED":
        doc["state"] = "TAINTED"
        doc["claims"] = _recompute_claims("TAINTED")
        doc["history"] = list(data.get("history") or [])
        doc["history"].append({
            "at": now_iso(), "from": "ENABLED", "to": "TAINTED",
            "reason": "LEGACY_ENABLED_NOT_TRUSTED",
            "evidence": {"note": "the legacy ENABLED state did not prove admission, activation or dispatch"},
        })
        return doc
    if raw_state not in STATES:
        doc["state"] = "TAINTED"
        doc["claims"] = _recompute_claims("TAINTED")
        doc["history"].append({"at": now_iso(), "from": raw_state, "to": "TAINTED",
                               "reason": "UNKNOWN_STATE_IN_FILE", "evidence": {"state": raw_state}})
        return doc

    doc["state"] = raw_state
    doc["claims"] = _recompute_claims(raw_state,
                                      stock_restore_verified=bool(data.get("stock_restore_verified")))
    doc["history"] = list(data.get("history") or [])
    if data.get("schema") != SCHEMA:
        doc["history"].append({
            "at": now_iso(), "from": raw_state, "to": raw_state,
            "reason": "SCHEMA_MIGRATED", "evidence": {"from_schema": data.get("schema")},
        })
    return doc


def save_state(path: Path, state_doc: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state_doc, indent=1, ensure_ascii=False)
    handle, temp_name = tempfile.mkstemp(prefix=".state-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def state_contract() -> dict:
    """Machine-readable mirror of RUNTIME_STATE_CONTRACT.md."""
    return {
        "schema": SCHEMA,
        "states": list(STATES),
        "initial_state": INITIAL_STATE,
        "allowed_transitions": {key: list(value) for key, value in ALLOWED_TRANSITIONS.items()},
        "claims_by_state": {key: dict(value) for key, value in CLAIMS_BY_STATE.items()},
        "claim_meanings": dict(CLAIM_MEANINGS),
        "unreachable_in_this_build": ["ACTIVE", "ACTUAL_DISPATCH_VERIFIED", "RESTART_REQUIRED"],
        "runtime_implementation_available": RUNTIME_IMPLEMENTATION_AVAILABLE,
        "legacy_states": {
            "ENABLED": "loaded as TAINTED; it proved nothing about admission or dispatch",
        },
    }
