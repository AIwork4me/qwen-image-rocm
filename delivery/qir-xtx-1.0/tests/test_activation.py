"""R01.2 -- activation truthfulness and the runtime state machine."""

import json

import pytest

from helpers import accepted_evaluation, make_identity, make_signature, signature_row, write_solutions_csv

from qir_xtx import activation, state
from qir_xtx.identity import evaluate_identity


def _admitted_table(tmp_path):
    return write_solutions_csv(tmp_path / "solutions.csv", [signature_row(make_signature())])


def _not_admitted_table(tmp_path):
    return write_solutions_csv(tmp_path / "candidates.csv",
                               [signature_row(admission="CANDIDATE")])


def _read_state(state_dir):
    return json.loads((state_dir / "state.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

def test_off_is_the_initial_state():
    document = state.new_state()
    assert document["state"] == "OFF"
    assert document["claims"]["optimization_live"] is False
    assert document["claims"]["config_validated"] is False


def test_allowed_transitions_are_explicit():
    document = state.new_state()
    document = state.transition(document, "CANDIDATE", "profile named")
    document = state.transition(document, "CONFIG_VALIDATED", "configuration validated")
    assert document["state"] == "CONFIG_VALIDATED"
    assert document["claims"] == {
        "optimization_live": False,
        "dispatch_verified": False,
        "config_validated": True,
        "stock_restored": False,
        "activation_implemented": False,
    }
    document = state.transition(document, "OFF", "rollback")
    assert document["state"] == "OFF"


def test_active_is_unreachable_without_a_runtime():
    document = state.new_state()
    document = state.transition(document, "CANDIDATE", "profile named")
    document = state.transition(document, "CONFIG_VALIDATED", "configuration validated")
    with pytest.raises(state.RuntimeStateError) as error:
        state.transition(document, "ACTIVE", "try to enable")
    assert error.value.code == "ACTIVATION_NOT_IMPLEMENTED"


def test_restart_required_is_unreachable_without_a_runtime():
    document = state.new_state()
    document = state.transition(document, "CANDIDATE", "profile named")
    document = state.transition(document, "CONFIG_VALIDATED", "configuration validated")
    with pytest.raises(state.RuntimeStateError) as error:
        state.transition(document, "RESTART_REQUIRED", "needs restart")
    assert error.value.code == "ACTIVATION_NOT_IMPLEMENTED"


def test_actual_dispatch_verified_requires_receipt():
    document = state.new_state()
    document = state.transition(document, "CANDIDATE", "profile named")
    document = state.transition(document, "CONFIG_VALIDATED", "configuration validated")
    document = state.transition(document, "ACTIVE", "runtime available", runtime_available=True)
    with pytest.raises(state.RuntimeStateError) as error:
        state.transition(document, "ACTUAL_DISPATCH_VERIFIED", "verify")
    assert error.value.code == "DISPATCH_EVIDENCE_REQUIRED"


def test_illegal_transition_is_rejected():
    document = state.new_state()
    with pytest.raises(state.RuntimeStateError) as error:
        state.transition(document, "ACTIVE", "skip everything", runtime_available=True)
    assert error.value.code == "ILLEGAL_TRANSITION"


def test_taint_requires_a_reason():
    document = state.new_state()
    document = state.transition(document, "CANDIDATE", "profile named")
    with pytest.raises(state.RuntimeStateError) as error:
        state.transition(document, "TAINTED", "  ")
    assert error.value.code == "REASON_REQUIRED"
    document = state.transition(document, "TAINTED", "unexpected state file")
    assert document["state"] == "TAINTED"
    document = state.transition(document, "OFF", "rollback")
    assert document["state"] == "OFF"


def test_legacy_enabled_state_is_loaded_as_tainted(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"state": "ENABLED", "profile": "PERFORMANCE",
                                "history": []}), encoding="utf-8")
    document = state.load_state(path)
    assert document["state"] == "TAINTED"
    assert document["history"][-1]["reason"] == "LEGACY_ENABLED_NOT_TRUSTED"
    assert document["claims"]["optimization_live"] is False


def test_unknown_state_in_file_is_tainted(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"state": "OPTIMIZED", "history": []}), encoding="utf-8")
    assert state.load_state(path)["state"] == "TAINTED"


def test_tampered_claims_are_recomputed_from_the_state(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({
        "schema": state.SCHEMA,
        "state": "OFF",
        "claims": {"optimization_live": True, "dispatch_verified": True},
        "history": [],
    }), encoding="utf-8")
    document = state.load_state(path)
    assert document["claims"]["optimization_live"] is False
    assert document["claims"]["dispatch_verified"] is False


def test_unreadable_state_file_is_tainted(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{broken", encoding="utf-8")
    assert state.load_state(path)["state"] == "TAINTED"


def test_save_state_is_atomic_and_roundtrips(tmp_path):
    path = tmp_path / "nested" / "state.json"
    document = state.transition(state.new_state(), "CANDIDATE", "profile named")
    state.save_state(path, document)
    assert json.loads(path.read_text(encoding="utf-8"))["state"] == "CANDIDATE"
    assert not list(path.parent.glob("*.tmp"))


# ---------------------------------------------------------------------------
# Activation planning
# ---------------------------------------------------------------------------

def test_activation_requires_an_established_identity():
    plan = activation.plan_activation(
        "PERFORMANCE", {"status": "LOADED", "entries": [signature_row()]},
        evaluate_identity(make_identity(rocm_sdk_version=None)),
    )
    assert plan["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert plan["exit_code"] == activation.EXIT_IDENTITY


def test_activation_requires_the_target_sdk():
    plan = activation.plan_activation(
        "PERFORMANCE", {"status": "LOADED", "entries": [signature_row()]},
        evaluate_identity(make_identity(rocm_sdk_version="7.14.1")),
    )
    assert plan["status"] == "SDK_IDENTITY_NOT_ACCEPTED"
    assert plan["exit_code"] == activation.EXIT_IDENTITY


def test_nonempty_but_unadmitted_table_is_refused():
    table = {"status": "LOADED", "entries": [signature_row(admission="CANDIDATE")]}
    plan = activation.plan_activation("PERFORMANCE", table, accepted_evaluation())
    assert plan["status"] == "NO_ADMITTED_SOLUTION"
    assert plan["exit_code"] == activation.EXIT_NOT_ADMITTED
    assert "non-empty table is not an admission" in plan["note"]


def test_profile_must_be_known():
    plan = activation.plan_activation("does-not-exist", {"status": "EMPTY", "entries": []},
                                      accepted_evaluation())
    assert plan["status"] == "PROFILE_UNKNOWN"
    assert plan["exit_code"] == activation.EXIT_USAGE


def test_profile_policy_gate_refuses_when_a_runtime_would_exist():
    table = {"status": "LOADED", "entries": [signature_row()]}
    registry = {"profiles": {"PERFORMANCE": {"state": "OFF", "admission": "NOT_ADMITTED"}}}
    plan = activation.plan_activation("PERFORMANCE", table, accepted_evaluation(),
                                      registry=registry, runtime_available=True)
    assert plan["status"] == "PROFILE_NOT_ADMITTED"
    assert plan["exit_code"] == activation.EXIT_NOT_ADMITTED


def test_runtime_gate_reports_not_implemented():
    table = {"status": "LOADED", "entries": [signature_row()]}
    plan = activation.plan_activation("PERFORMANCE", table, accepted_evaluation())
    assert plan["status"] == "ACTIVATION_NOT_IMPLEMENTED"
    assert plan["exit_code"] == activation.EXIT_ACTIVATION_NOT_IMPLEMENTED
    assert plan["state_after"] == "CONFIG_VALIDATED"
    assert plan["activation_implemented"] is False


# ---------------------------------------------------------------------------
# Activation CLI semantics (library level)
# ---------------------------------------------------------------------------

def test_enable_without_a_table_writes_no_state(tmp_path):
    state_dir = tmp_path / "state"
    code, payload = activation.run_enable("PERFORMANCE", None, state_dir,
                                          identity_eval=accepted_evaluation())
    assert code == activation.EXIT_NOT_ADMITTED
    assert payload["status"] == "NO_ADMITTED_SOLUTION"
    assert not (state_dir / "state.json").exists()
    assert payload["claims"]["optimization_live"] is False


def test_enable_with_an_empty_table_writes_no_state(tmp_path):
    state_dir = tmp_path / "state"
    table = write_solutions_csv(tmp_path / "empty.csv", [])
    code, payload = activation.run_enable("PERFORMANCE", table, state_dir,
                                          identity_eval=accepted_evaluation())
    assert code == activation.EXIT_NOT_ADMITTED
    assert not (state_dir / "state.json").exists()


def test_enable_with_a_non_target_identity_writes_no_state(tmp_path):
    state_dir = tmp_path / "state"
    table = _admitted_table(tmp_path)
    identity = evaluate_identity(make_identity(rocm_sdk_version="7.14.1"))
    code, payload = activation.run_enable("PERFORMANCE", table, state_dir,
                                          identity_eval=identity)
    assert code == activation.EXIT_IDENTITY
    assert not (state_dir / "state.json").exists()


def test_enable_with_admitted_solution_reports_not_implemented_and_never_active(tmp_path):
    state_dir = tmp_path / "state"
    table = _admitted_table(tmp_path)
    code, payload = activation.run_enable("PERFORMANCE", table, state_dir,
                                          identity_eval=accepted_evaluation())
    assert code == activation.EXIT_ACTIVATION_NOT_IMPLEMENTED
    assert payload["status"] == "ACTIVATION_NOT_IMPLEMENTED"
    assert payload["state_after"] == "CONFIG_VALIDATED"
    assert payload["claims"]["optimization_live"] is False
    assert payload["claims"]["dispatch_verified"] is False
    assert payload["claims"]["activation_implemented"] is False

    stored = _read_state(state_dir)
    assert stored["state"] == "CONFIG_VALIDATED"
    raw = (state_dir / "state.json").read_text(encoding="utf-8")
    assert '"ENABLED"' not in raw
    assert '"ACTIVE"' not in raw


def test_enable_refuses_a_tainted_state(tmp_path):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "state.json").write_text(json.dumps({"state": "ENABLED"}), encoding="utf-8")
    table = _admitted_table(tmp_path)
    code, payload = activation.run_enable("PERFORMANCE", table, state_dir,
                                          identity_eval=accepted_evaluation())
    assert code == activation.EXIT_ILLEGAL_TRANSITION
    assert payload["state_before"] == "TAINTED"
    assert payload["status"] == "ILLEGAL_TRANSITION"


def test_rollback_sets_off_but_does_not_claim_stock_restored(tmp_path):
    state_dir = tmp_path / "state"
    table = _admitted_table(tmp_path)
    activation.run_enable("PERFORMANCE", table, state_dir,
                          identity_eval=accepted_evaluation())
    code, payload = activation.run_rollback(state_dir)
    assert code == activation.EXIT_OK
    assert payload["state_after"] == "OFF"
    assert payload["claims"]["stock_restored"] is False
    assert "not proof" in payload["note"]
    assert "underlying stock library path" in payload["note"]


def test_rollback_with_restore_evidence_can_claim_stock_restored(tmp_path):
    state_dir = tmp_path / "state"
    table = _admitted_table(tmp_path)
    activation.run_enable("PERFORMANCE", table, state_dir,
                          identity_eval=accepted_evaluation())
    evidence = tmp_path / "stock_compare.json"
    evidence.write_text('{"raw_bytes_equal": true}', encoding="utf-8")
    code, payload = activation.run_rollback(state_dir, stock_restore_evidence=evidence)
    assert code == activation.EXIT_OK
    assert payload["claims"]["stock_restored"] is True
    assert _read_state(state_dir)["claims"]["stock_restored"] is True


def test_rollback_when_already_off_is_idempotent(tmp_path):
    state_dir = tmp_path / "state"
    code, payload = activation.run_rollback(state_dir)
    assert code == activation.EXIT_OK
    assert payload["already_off"] is True
    assert payload["state_after"] == "OFF"
    assert payload["claims"]["stock_restored"] is False
    assert (state_dir / "state.json").is_file()


def test_status_reports_claims_and_meanings(tmp_path):
    state_dir = tmp_path / "state"
    code, payload = activation.run_status(state_dir)
    assert code == activation.EXIT_OK
    assert payload["state"] == "OFF"
    assert payload["claims"]["optimization_live"] is False
    assert "config_validated" in payload["claim_meanings"]
