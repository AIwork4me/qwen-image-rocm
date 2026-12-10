"""R01.1/R01.3/R01.6 -- guard, layered health and truthful statuses."""

import json

import pytest

from helpers import (GPU, fake_selftest_runner, load_manifest, make_identity,
                     save_manifest, signature_row, write_package, write_solutions_csv)

from qir_xtx import guard
from qir_xtx.errors import GuardError


def _gpu(**overrides):
    value = dict(GPU)
    value.update(overrides)
    return value


# ---------------------------------------------------------------------------
# Hardware gate
# ---------------------------------------------------------------------------

def test_wrong_arch_is_rejected():
    with pytest.raises(GuardError) as error:
        guard.check_hardware(gpu=_gpu(arch="gfx1101"), identity=make_identity())
    assert error.value.code == "ARCH_MISMATCH"
    assert error.value.layer == "gpu_identity"


def test_vram_below_floor_is_rejected_as_hardware_only():
    with pytest.raises(GuardError) as error:
        guard.check_hardware(gpu=_gpu(vram_bytes=20 * 2 ** 30, vram_gib=20.0),
                             identity=make_identity())
    assert error.value.code == "VRAM_BELOW_FLOOR"
    assert "not a memory profile" in error.value.message


def test_missing_gpu_is_rejected():
    with pytest.raises(GuardError) as error:
        guard.check_hardware(gpu={"available": False}, identity=make_identity())
    assert error.value.code == "GPU_UNAVAILABLE"


def test_unestablished_identity_blocks_the_hardware_gate():
    with pytest.raises(GuardError) as error:
        guard.check_hardware(gpu=_gpu(), identity=make_identity(rocm_sdk_version=None))
    assert error.value.code == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert error.value.layer == "sdk_identity"


def test_non_target_sdk_blocks_the_hardware_gate():
    with pytest.raises(GuardError) as error:
        guard.check_hardware(gpu=_gpu(), identity=make_identity(rocm_sdk_version="7.14.1"))
    assert error.value.code == "SDK_VERSION_NOT_TARGET"


def test_target_sdk_with_hip_7_passes_the_hardware_gate():
    checked = guard.check_hardware(gpu=_gpu(), identity=make_identity())
    assert checked["gpu"]["arch"] == "gfx1100"
    assert checked["sdk_identity"]["accepted"] is True
    assert checked["hardware_capacity"]["vram_gib"] == pytest.approx(23.98)
    assert checked["hardware_capacity"]["meaning"].startswith("hardware capacity only")


def test_invalid_required_sdk_parameter_is_rejected():
    with pytest.raises(GuardError) as error:
        guard.check_hardware(required_sdk="ten", gpu=_gpu(), identity=make_identity())
    assert error.value.code == "TARGET_INVALID"


# ---------------------------------------------------------------------------
# Layered health
# ---------------------------------------------------------------------------

def test_health_without_gpu_is_not_established():
    report = guard.health(gpu_probe=lambda: {"available": False, "reason": "test"},
                          sdk_identity=make_identity(rocm_sdk_version="7.14.1"))
    data = report.to_dict()
    assert data["gpu_identity"] == "FAIL"
    assert data["compatibility"] == "NOT_ESTABLISHED"
    assert data["numerical_selftest"] == "NOT_ESTABLISHED"
    assert data["memory_profile"] == "MEMORY_PROFILE_NOT_ESTABLISHED"
    assert data["product_qualified"] == "NOT_ESTABLISHED"


def test_numerical_pass_does_not_imply_dispatch_pass():
    report = guard.health(gpu_probe=_gpu, sdk_identity=make_identity(),
                          selftest_runner=fake_selftest_runner)
    data = report.to_dict()
    assert data["numerical_selftest"] == "PASS"
    assert data["gemm_dispatch"] == "NOT_VERIFIED"
    assert data["product_qualified"] == "NOT_ESTABLISHED"
    assert data["detail"]["numerical_pass_implies_dispatch_pass"] is False
    assert data["detail"]["selftest"]["dispatch_pass"] == "NOT_VERIFIED"


def test_masquerading_stock_fallback_fails_dispatch():
    receipt = {
        "claimed": {"profile": "PERFORMANCE", "solution_id": "s1", "backend": "hipblaslt",
                    "signature_key": "a" * 64, "library_name": "hipblaslt",
                    "library_sha256": "b" * 64},
        "observed": {"backend": "stock", "algorithm": "rocblas-stock", "dispatch_id": "d-1",
                     "library_name": "rocblas", "library_sha256": "c" * 64},
    }
    report = guard.health(gpu_probe=_gpu, sdk_identity=make_identity(),
                          selftest_runner=fake_selftest_runner, receipt=receipt)
    data = report.to_dict()
    assert data["numerical_selftest"] == "PASS"
    assert data["gemm_dispatch"] == "FAIL"
    assert data["detail"]["dispatch"]["status"] == "STOCK_FALLBACK_MASQUERADE"


def test_nonempty_solution_table_is_not_an_admission(tmp_path):
    table = tmp_path / "solutions.csv"
    write_solutions_csv(table, [signature_row(admission="CANDIDATE")])
    report = guard.health(gpu_probe=_gpu, sdk_identity=make_identity(),
                          selftest_runner=fake_selftest_runner, solutions=table)
    data = report.to_dict()
    assert data["solution_table"] == "LOADED_NOT_ADMITTED"
    assert data["detail"]["solution_table"]["entries"] == 1
    assert data["detail"]["solution_table"]["admitted_entries"] == 0


def test_empty_solution_table_is_reported_as_empty(tmp_path):
    table = tmp_path / "solutions.csv"
    write_solutions_csv(table, [])
    report = guard.health(gpu_probe=_gpu, sdk_identity=make_identity(),
                          selftest_runner=fake_selftest_runner, solutions=table)
    assert report.to_dict()["solution_table"] == "EMPTY"


def test_admitted_table_is_reported_as_pass(tmp_path):
    table = tmp_path / "solutions.csv"
    write_solutions_csv(table, [signature_row()])
    report = guard.health(gpu_probe=_gpu, sdk_identity=make_identity(),
                          selftest_runner=fake_selftest_runner, solutions=table)
    assert report.to_dict()["solution_table"] == "PASS"


def test_memory_capacity_alone_never_yields_a_memory_pass():
    report = guard.health(gpu_probe=_gpu, sdk_identity=make_identity(),
                          selftest_runner=fake_selftest_runner)
    data = report.to_dict()
    memory = data["detail"]["memory"]
    assert data["memory_profile"] == "MEMORY_PROFILE_NOT_ESTABLISHED"
    assert memory["capacity_alone_is_not_a_profile"] is True
    assert memory["components"]["hardware_capacity"]["vram_gib"] == pytest.approx(23.98)
    assert memory["components"]["model_memory_qualification"] is None
    codes = {reason["code"] for reason in memory["reasons"]}
    assert "MODEL_MEMORY_QUALIFICATION_NOT_RECORDED" in codes


def test_health_reports_non_target_sdk_but_keeps_identity_established():
    report = guard.health(gpu_probe=_gpu, sdk_identity=make_identity(rocm_sdk_version="7.14.1"),
                          selftest_runner=fake_selftest_runner)
    data = report.to_dict()
    assert data["sdk_identity"] == "SDK_IDENTITY_ESTABLISHED"
    assert data["detail"]["sdk_identity"]["accepted"] is False
    assert data["compatibility"] == "NOT_ESTABLISHED"


def test_health_marks_a_bad_manifest_as_fail(tmp_path):
    manifest = write_package(tmp_path / "pkg", {"a.txt": "hello"},
                             evidence={"e.txt": "evidence"})
    data = load_manifest(manifest)
    data["files"]["a.txt"]["sha256"] = "0" * 64
    save_manifest(manifest, data)
    report = guard.health(manifest=manifest, gpu_probe=_gpu, sdk_identity=make_identity(),
                          selftest_runner=fake_selftest_runner)
    assert report.to_dict()["package_integrity"] == "FAIL"


def test_health_verifies_a_valid_manifest(tmp_path):
    manifest = write_package(tmp_path / "pkg", {"a.txt": "hello"},
                             evidence={"e.txt": "evidence"})
    report = guard.health(manifest=manifest, gpu_probe=_gpu, sdk_identity=make_identity(),
                          selftest_runner=fake_selftest_runner)
    data = report.to_dict()
    assert data["package_integrity"] == "PASS"
    assert data["detail"]["package"]["verified_files"] == 2


def test_health_report_carries_governance_claims():
    report = guard.health(gpu_probe=_gpu, sdk_identity=make_identity(),
                          selftest_runner=fake_selftest_runner)
    data = report.to_dict()
    assert data["detail"]["product_admission"] == "PRODUCT_ADMISSION_NOT_ESTABLISHED"
    assert data["detail"]["package_label"] == "RESEARCH_ENGINEERING_CANDIDATE"
    assert data["detail"]["profile_default_state"] == "OFF"
    assert data["detail"]["runtime_implementation_available"] is False
    assert data["conv_dispatch"] == "NOT_IMPLEMENTED"
    assert data["attention_backend"] == "NOT_IMPLEMENTED"
    assert data["worker"] == "NOT_IMPLEMENTED"


def test_health_json_matches_health():
    data = guard.health_json(gpu_probe=_gpu, sdk_identity=make_identity(),
                             selftest_runner=fake_selftest_runner)
    assert data["product_qualified"] == "NOT_ESTABLISHED"
    json.dumps(data)  # must be serialisable
