"""R01.1 -- the SDK identity record must not be derived from HIP."""

import json

import pytest

from helpers import GPU, ROOT, make_identity

from qir_xtx import identity
from qir_xtx.errors import GuardError


@pytest.fixture(scope="module")
def probed():
    return identity.probe_sdk_identity(gpu=GPU)


def _codes(evaluation):
    return {rejection["code"] for rejection in evaluation["rejections"]}


def test_sdk_10_2_with_hip_7_is_accepted_not_rejected():
    evaluation = identity.evaluate_identity(make_identity())
    assert evaluation["status"] == "SDK_IDENTITY_ESTABLISHED"
    assert evaluation["accepted"] is True
    assert evaluation["target"] == {"sdk": "10.2", "matched": True}
    assert evaluation["profile_must_stay_disabled"] is False
    record = evaluation["identity"]
    assert record["rocm_sdk_version"] == "10.2.0"
    assert record["hip_runtime_version"] == "7.14.60850"


def test_matching_hip_does_not_approve_an_unknown_sdk():
    evaluation = identity.evaluate_identity(make_identity(rocm_sdk_version=None))
    assert evaluation["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert evaluation["accepted"] is False
    assert evaluation["profile_must_stay_disabled"] is True
    assert {"SDK_VERSION_MISSING", "SDK_VERSION_UNPARSEABLE"} <= _codes(evaluation)


def test_missing_sdk_source_is_rejected_even_with_a_version_string():
    evaluation = identity.evaluate_identity(
        make_identity(rocm_sdk_version="10.2.0", sdk_version_source=None)
    )
    assert evaluation["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert "SDK_VERSION_SOURCE_MISSING" in _codes(evaluation)


def test_sdk_version_sourced_from_hip_is_rejected():
    evaluation = identity.evaluate_identity(
        make_identity(rocm_sdk_version="7.14.60850", sdk_version_source="hip_runtime")
    )
    assert evaluation["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert "SDK_VERSION_DERIVED_FROM_HIP" in _codes(evaluation)


def test_sdk_version_sourced_from_torch_hip_is_rejected():
    evaluation = identity.evaluate_identity(
        make_identity(rocm_sdk_version="10.2.0", sdk_version_source="torch_version_hip")
    )
    assert evaluation["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert "SDK_VERSION_DERIVED_FROM_HIP" in _codes(evaluation)


def test_established_but_non_target_sdk_keeps_profile_disabled():
    evaluation = identity.evaluate_identity(make_identity(rocm_sdk_version="7.14.1"))
    assert evaluation["status"] == "SDK_IDENTITY_ESTABLISHED"
    assert evaluation["accepted"] is False
    assert evaluation["profile_must_stay_disabled"] is True
    assert "SDK_VERSION_NOT_TARGET" in _codes(evaluation)


def test_missing_library_hash_is_a_hard_rejection():
    hashes = {lib: "a" * 64 for lib in identity.REQUIRED_LIBRARIES}
    del hashes["miopen"]
    evaluation = identity.evaluate_identity(make_identity(loaded_library_hashes=hashes))
    assert evaluation["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert "LOADED_LIBRARY_HASH_MISSING" in _codes(evaluation)


def test_invalid_library_hash_is_a_hard_rejection():
    hashes = {lib: "a" * 64 for lib in identity.REQUIRED_LIBRARIES}
    hashes["rocblas"] = "not-a-hash"
    evaluation = identity.evaluate_identity(make_identity(loaded_library_hashes=hashes))
    assert evaluation["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert "LOADED_LIBRARY_HASH_INVALID" in _codes(evaluation)


def test_missing_library_version_is_a_hard_rejection():
    evaluation = identity.evaluate_identity(make_identity(hipblaslt_version=None))
    assert evaluation["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert "REQUIRED_LIBRARY_VERSION_MISSING" in _codes(evaluation)


def test_platform_identity_must_be_complete():
    evaluation = identity.evaluate_identity(make_identity(
        platform_identity={"os": "Linux", "machine": "x86_64", "python": "3.12.16",
                           "rocm_path": "UNKNOWN", "gpu_arch": "gfx1100"}
    ))
    assert evaluation["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert "PLATFORM_IDENTITY_INCOMPLETE" in _codes(evaluation)


def test_torch_build_must_match_hip():
    evaluation = identity.evaluate_identity(make_identity(torch_build="2.12.0+rocm7.13.1"))
    assert evaluation["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert "HIP_RUNTIME_TORCH_MISMATCH" in _codes(evaluation)


def test_torch_build_must_be_a_rocm_build():
    evaluation = identity.evaluate_identity(make_identity(torch_build="2.12.0"))
    assert evaluation["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert "TORCH_BUILD_NOT_ROCM" in _codes(evaluation)


def test_require_identity_raises_typed_guard_errors():
    with pytest.raises(GuardError) as not_established:
        identity.require_identity(
            identity.evaluate_identity(make_identity(rocm_sdk_version=None))
        )
    assert not_established.value.code == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert not_established.value.layer == "sdk_identity"

    with pytest.raises(GuardError) as not_target:
        identity.require_identity(identity.evaluate_identity(make_identity(rocm_sdk_version="7.14.1")))
    assert not_target.value.code == "SDK_VERSION_NOT_TARGET"


def test_identity_hash_is_stable_and_content_bound():
    first = make_identity()
    second = make_identity()
    changed = make_identity(rocblas_version="5.6.0")
    assert first.identity_sha256 == second.identity_sha256
    assert first.identity_sha256 != changed.identity_sha256


def test_contract_file_matches_the_enforcing_code():
    on_disk = json.loads((ROOT / "SDK_IDENTITY_CONTRACT.json").read_text(encoding="utf-8"))
    assert on_disk == identity.sdk_identity_contract()


def test_live_probe_never_derives_sdk_from_hip(probed):
    assert probed.sdk_version_source in (None, *identity.ALLOWED_SDK_VERSION_SOURCES)
    if probed.rocm_sdk_version:
        assert probed.sdk_version_source in identity.ALLOWED_SDK_VERSION_SOURCES
        assert probed.rocm_sdk_version != probed.evidence["hip_version_sources"]["torch_version_hip"]
    evaluation = identity.evaluate_identity(probed)
    assert evaluation["profile_must_stay_disabled"] is True


def test_live_probe_reports_not_established_when_library_versions_are_missing(probed):
    if None in (probed.hipblaslt_version, probed.miopen_version):
        evaluation = identity.evaluate_identity(probed)
        assert evaluation["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
        assert "REQUIRED_LIBRARY_VERSION_MISSING" in _codes(evaluation)


def test_live_probe_records_real_library_hashes(probed):
    for lib, digest in probed.loaded_library_hashes.items():
        assert len(digest) == 64 and digest == digest.lower()
    if probed.evidence.get("gpu", {}).get("available"):
        assert probed.platform_identity["gpu_arch"].startswith("gfx")
