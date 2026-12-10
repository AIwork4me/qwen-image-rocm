"""R01.8 -- research candidate governance, profile defaults and runbook executability."""

import json
import re

from helpers import ROOT

from qir_xtx import PRODUCT_ADMISSION, PACKAGE_LABEL, state


def _profiles():
    return json.loads((ROOT / "configs" / "profiles.json").read_text(encoding="utf-8"))


def test_package_is_labelled_as_a_research_candidate():
    assert PACKAGE_LABEL == "RESEARCH_ENGINEERING_CANDIDATE"
    assert PRODUCT_ADMISSION == "PRODUCT_ADMISSION_NOT_ESTABLISHED"
    assert _profiles()["package_label"] == PACKAGE_LABEL
    assert _profiles()["product_admission"] == PRODUCT_ADMISSION


def test_profiles_schema_and_default_state():
    profiles = _profiles()
    assert profiles["schema"] == "qir-xtx-profiles/2"
    assert profiles["default_state"] == "OFF"
    assert profiles["activation_policy"]["runtime_implementation_available"] is False
    assert profiles["activation_policy"]["requires_admitted_signature"] is True


def test_every_profile_is_off_and_not_admitted():
    for name, spec in _profiles()["profiles"].items():
        assert spec["state"] == "OFF", name
        assert spec["admission"] == "NOT_ADMITTED", name
        assert spec["enabled"] is False, name
        assert spec["solutions"] == [], name


def test_readme_states_the_governance_position():
    text = (ROOT / "00_README_CN.md").read_text(encoding="utf-8")
    assert "PRODUCT_ADMISSION_NOT_ESTABLISHED" in text
    assert "RESEARCH_ENGINEERING_CANDIDATE" in text


def test_runbooks_only_reference_modules_that_exist():
    for path in sorted(ROOT.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for module in re.findall(r"python3? -m qir_xtx\.([a-zA-Z0-9_.]+)", text):
            target = ROOT / "src" / "qir_xtx"
            for part in module.split("."):
                target = target / part
            assert target.with_suffix(".py").is_file() or (target / "__init__.py").is_file(), \
                f"{path.name} references missing module qir_xtx.{module}"


def test_runbooks_only_reference_scripts_that_exist():
    for path in sorted(ROOT.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for script in re.findall(r"python3? (scripts/[a-zA-Z0-9_]+\.py)", text):
            assert (ROOT / script).is_file(), f"{path.name} references missing script {script}"


def test_state_contract_document_covers_every_state():
    text = (ROOT / "RUNTIME_STATE_CONTRACT.md").read_text(encoding="utf-8")
    contract = state.state_contract()
    for name in contract["states"]:
        assert name in text, f"{name} missing from RUNTIME_STATE_CONTRACT.md"
    for claim in contract["claim_meanings"]:
        assert claim in text, f"claim {claim} missing from RUNTIME_STATE_CONTRACT.md"
    assert "ACTIVATION_NOT_IMPLEMENTED" in text


def test_rca_document_exists_with_file_line_references():
    text = (ROOT / "TRANSFER_SCAFFOLD_RCA.md").read_text(encoding="utf-8")
    for requirement in ("R01.1", "R01.2", "R01.3", "R01.4", "R01.5", "R01.6", "R01.7", "R01.8"):
        assert requirement in text
    assert re.search(r"guard\.py:\d+", text), "RCA must cite concrete file:line evidence"
    assert re.search(r"scripts/activate_profile\.py:\d+", text)


def test_gate_verdict_is_complete_and_honest():
    verdict = json.loads((ROOT / "R01_GATE_VERDICT.json").read_text(encoding="utf-8"))
    assert verdict["package"] == "qir-xtx-1.1.0"
    assert verdict["product_admission"] == PRODUCT_ADMISSION
    ids = {item["requirement"] for item in verdict["requirements"]}
    assert ids == {"R01.1", "R01.2", "R01.3", "R01.4", "R01.5", "R01.6", "R01.7", "R01.8"}
    for item in verdict["requirements"]:
        assert item["status"] in ("FIXED", "NOT_IMPLEMENTED", "BLOCKED")
        assert item["evidence"]
    assert verdict["gpu_linux_qualification_performed"] is False


def test_cpu_acceptance_states_no_physical_qualification():
    acceptance = json.loads((ROOT / "DELIVERY_CPU_ACCEPTANCE.json").read_text(encoding="utf-8"))
    assert acceptance["gpu_linux_qualification_performed"] is False
    assert "no gpu/linux physical qualification" in acceptance["statement"].lower()
    codes = [command["exit_code"] for command in acceptance["commands"]]
    assert {2, 3, 4, 5} <= set(codes), "CPU acceptance must record refusal exit codes"
    assert acceptance["pytest"]["summary"]
    assert acceptance["timestamp"].endswith("+08:00")
