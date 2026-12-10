"""R01.6 -- memory status decomposition: capacity is not a profile."""

from qir_xtx import memory


def _components(**overrides):
    values = {
        "hardware": memory.hardware_capacity(25_753_026_560, "gfx1100"),
        "budget": memory.runtime_budget(22.0, allocator_gib=22.0, source="runtime config"),
        "qualification": memory.model_memory_qualification(
            dedicated_peak_gib=21.5, shared_spill_gib=0.0,
            method="per-process GPU counters", evidence_path="evidence/vram.jsonl",
            model_sha256="a" * 64),
        "peak": memory.sampled_peak(21.5, 1200, "per-process counters", source="vram.jsonl"),
        "workload": memory.workload_result(True, "2048x2048", 40, 355.5,
                                           "evidence/run.json"),
    }
    values.update(overrides)
    return values


def test_capacity_alone_is_not_a_profile():
    status = memory.status_from_hardware(25_753_026_560, "gfx1100")
    assert status["verdict"] == "MEMORY_PROFILE_NOT_ESTABLISHED"
    assert status["capacity_alone_is_not_a_profile"] is True
    assert status["components"]["hardware_capacity"]["vram_gib"] == 23.98
    assert status["components"]["model_memory_qualification"] is None


def test_large_capacity_without_a_model_run_stays_unknown():
    status = memory.evaluate_memory_status(hardware=memory.hardware_capacity(48 * 2 ** 30, "gfx1100"))
    assert status["verdict"] == "MEMORY_PROFILE_NOT_ESTABLISHED"
    codes = {reason["code"] for reason in status["reasons"]}
    assert "MODEL_MEMORY_QUALIFICATION_NOT_RECORDED" in codes


def test_complete_evidence_can_pass():
    status = memory.evaluate_memory_status(**_components())
    assert status["verdict"] == "MEMORY_PROFILE_PASS"
    assert all(check["ok"] for check in status["checks"])


def test_peak_over_budget_fails():
    status = memory.evaluate_memory_status(**_components(
        peak=memory.sampled_peak(22.46, 1200, "per-process counters")))
    assert status["verdict"] == "MEMORY_PROFILE_FAIL"
    assert "PEAK_EXCEEDS_BUDGET" in {reason["code"] for reason in status["reasons"]}


def test_shared_spill_fails():
    status = memory.evaluate_memory_status(**_components(
        qualification=memory.model_memory_qualification(
            dedicated_peak_gib=22.46, shared_spill_gib=4.37,
            method="per-process GPU counters", evidence_path="evidence/vram.jsonl")))
    assert status["verdict"] == "MEMORY_PROFILE_FAIL"
    assert "SHARED_MEMORY_SPILL" in {reason["code"] for reason in status["reasons"]}


def test_incomplete_workload_is_not_a_pass():
    status = memory.evaluate_memory_status(**_components(
        workload=memory.workload_result(False, "2048x2048", 40, 100.0, None)))
    assert status["verdict"] == "MEMORY_PROFILE_FAIL"
    assert "WORKLOAD_NOT_COMPLETED" in {reason["code"] for reason in status["reasons"]}


def test_unqualified_model_is_not_a_pass():
    status = memory.evaluate_memory_status(**_components(
        qualification=memory.model_memory_qualification(
            dedicated_peak_gib=21.5, shared_spill_gib=0.0,
            method=None, evidence_path=None)))
    assert status["verdict"] == "MEMORY_PROFILE_NOT_ESTABLISHED"
    codes = {reason["code"] for reason in status["reasons"]}
    assert "MODEL_MEMORY_QUALIFICATION_NOT_RECORDED" in codes


def test_missing_sampled_peak_is_not_a_pass():
    status = memory.evaluate_memory_status(**_components(peak=None))
    assert status["verdict"] == "MEMORY_PROFILE_NOT_ESTABLISHED"
    codes = {reason["code"] for reason in status["reasons"]}
    assert "SAMPLED_PEAK_NOT_RECORDED" in codes


def test_missing_runtime_budget_is_not_a_pass():
    status = memory.evaluate_memory_status(**_components(budget=None))
    assert status["verdict"] == "MEMORY_PROFILE_NOT_ESTABLISHED"
    codes = {reason["code"] for reason in status["reasons"]}
    assert "RUNTIME_BUDGET_NOT_RECORDED" in codes


def test_components_are_preserved_separately():
    status = memory.evaluate_memory_status(**_components())
    components = status["components"]
    assert set(components) == {"hardware_capacity", "runtime_budget",
                               "model_memory_qualification", "sampled_peak",
                               "workload_result"}
    assert components["hardware_capacity"]["vram_gib"] == 23.98
    assert components["sampled_peak"]["peak_gib"] == 21.5
    assert components["workload_result"]["steps"] == 40
