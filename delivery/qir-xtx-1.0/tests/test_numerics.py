"""R01.3 -- numerical self-test, mutations and dispatch honesty."""

import json
import struct

from helpers import ROOT
from qir_xtx import dispatch, mutation, numerics


def _bf16(value: float) -> bytes:
    packed = struct.unpack("<I", struct.pack("<f", value))[0]
    return struct.pack("<H", (packed >> 16) & 0xFFFF)


def _base():
    return mutation.baseline_capture()


def test_identical_outputs_pass():
    base = _base()
    result = numerics.compare(base, base, (4, 4), "bf16")
    assert result["verdict"] == "PASS"
    assert result["reason"] is None
    assert all(result["checks"].values())
    assert result["numerical_pass_implies_dispatch_pass"] is False
    assert result["dispatch_pass"] == "NOT_VERIFIED"


def test_nan_is_rejected_and_classified():
    base = _base()
    raw = base.raw[:10] + struct.pack("<H", 0x7FC0) + base.raw[12:]
    candidate = numerics.capture(raw, (4, 4), "bf16")
    result = numerics.compare(base, candidate, (4, 4), "bf16")
    assert result["verdict"] == "FAIL"
    assert result["reason"] == "NONFINITE_OUTPUT"
    assert result["nonfinite"]["candidate"]["kind"] == "NaN"
    assert result["nonfinite"]["candidate"]["nan"] == 1


def test_inf_is_rejected_and_classified():
    base = _base()
    raw = base.raw[:10] + struct.pack("<H", 0x7F80) + base.raw[12:]
    candidate = numerics.capture(raw, (4, 4), "bf16")
    result = numerics.compare(base, candidate, (4, 4), "bf16")
    assert result["reason"] == "NONFINITE_OUTPUT"
    assert result["nonfinite"]["candidate"]["kind"] == "Inf"
    assert result["nonfinite"]["candidate"]["inf"] == 1


def test_signed_zero_is_its_own_reason():
    base = _base()
    # element 6 is +0.0; flip the sign bit only
    raw = base.raw[:12] + struct.pack("<H", 0x8000) + base.raw[14:]
    candidate = numerics.capture(raw, (4, 4), "bf16")
    result = numerics.compare(base, candidate, (4, 4), "bf16")
    assert result["reason"] == "SIGNED_ZERO_MISMATCH"
    assert result["signed_zero_elements"] == 1
    assert result["other_differences"] == 0


def test_numerically_different_output_is_rejected():
    base = _base()
    raw = _bf16(1.0 + 2 ** -7) + base.raw[2:]
    candidate = numerics.capture(raw, (4, 4), "bf16")
    result = numerics.compare(base, candidate, (4, 4), "bf16")
    assert result["reason"] == "HASH_MISMATCH"
    assert result["other_differences"] == 1
    assert result["first_difference_element"] == 0


def test_truncated_output_is_rejected():
    base = _base()
    candidate = numerics.capture(base.raw[:-2], (4, 4), "bf16")
    result = numerics.compare(base, candidate, (4, 4), "bf16")
    assert result["reason"] == "TRUNCATED_OUTPUT"
    assert result["checks"]["element_count_matches"] is False


def test_wrong_dtype_is_rejected():
    base = _base()
    candidate = numerics.capture(base.raw, (4, 4), "fp16")
    result = numerics.compare(base, candidate, (4, 4), "bf16")
    assert result["reason"] == "DTYPE_MISMATCH"


def test_wrong_shape_is_rejected():
    base = _base()
    candidate = numerics.capture(base.raw, (2, 8), "bf16")
    result = numerics.compare(base, candidate, (4, 4), "bf16")
    assert result["reason"] == "SHAPE_MISMATCH"


def test_stock_fallback_masquerade_is_detected():
    receipt = {
        "claimed": {"profile": "PERFORMANCE", "solution_id": "s1", "backend": "hipblaslt",
                    "signature_key": "a" * 64, "library_name": "hipblaslt",
                    "library_sha256": "b" * 64},
        "observed": {"backend": "stock", "algorithm": "rocblas-stock", "dispatch_id": "d-1",
                     "library_name": "rocblas", "library_sha256": "c" * 64},
    }
    result = dispatch.verify_dispatch_claims(receipt)
    assert result["status"] == "STOCK_FALLBACK_MASQUERADE"
    assert result["may_claim_optimization"] is False


def test_dispatch_without_receipt_is_not_verified():
    result = dispatch.verify_dispatch_claims(None)
    assert result["status"] == "DISPATCH_NOT_VERIFIED"
    assert result["may_claim_dispatch"] is False


def test_complete_matching_receipt_verifies_dispatch_only():
    receipt = {
        "claimed": {"profile": "PERFORMANCE", "solution_id": "s1", "backend": "hipblaslt",
                    "signature_key": "a" * 64, "library_name": "hipblaslt",
                    "library_sha256": "b" * 64},
        "observed": {"backend": "hipblaslt", "algorithm": "s1", "dispatch_id": "d-1",
                     "library_name": "hipblaslt", "library_sha256": "b" * 64},
    }
    result = dispatch.verify_dispatch_claims(receipt)
    assert result["status"] == "ACTUAL_DISPATCH_VERIFIED"
    assert result["may_claim_dispatch"] is True
    assert "numerical PASS remains a separate layer" in result["note"]


def test_finiteness_is_verified_from_the_bytes_not_the_flag():
    base = _base()
    candidate = numerics.capture(base.raw, (4, 4), "bf16", finite=None)
    result = numerics.compare(base, candidate, (4, 4), "bf16")
    assert result["verdict"] == "PASS"
    assert result["checks"]["finite"] is True


def test_a_producer_declared_nonfinite_output_fails():
    base = _base()
    candidate = numerics.capture(base.raw, (4, 4), "bf16", finite=False)
    result = numerics.compare(base, candidate, (4, 4), "bf16")
    assert result["verdict"] == "FAIL"
    assert result["reason"] == "NONFINITE_OUTPUT"


def test_selftest_detects_non_repeatable_runs():
    base = _base()
    altered = numerics.capture(_bf16(2.5) + base.raw[2:], (4, 4), "bf16")
    outputs = {0: base, 1: altered}

    def run(index):
        return outputs[index]

    result = numerics.selftest(run, (4, 4), "bf16")
    assert result["verdict"] == "FAIL"
    assert result["repeatable"] is False
    assert result["reason"] in ("HASH_MISMATCH", "REPEATABILITY_FAILURE")


def test_selftest_passes_for_repeatable_output():
    base = _base()
    result = numerics.selftest(lambda index: base, (4, 4), "bf16")
    assert result["verdict"] == "PASS"
    assert result["repeatable"] is True
    assert result["numerical_pass"] is True
    assert result["dispatch_pass"] == "NOT_VERIFIED"


def test_shipped_mutation_results_match_a_live_run():
    on_disk = json.loads((ROOT / "HEALTH_CHECK_MUTATION_RESULTS.json").read_text(encoding="utf-8"))
    live = mutation.run_mutation_suite()
    assert [entry["id"] for entry in on_disk["entries"]] == [entry["id"] for entry in live["entries"]]
    for stored, actual in zip(on_disk["entries"], live["entries"]):
        assert stored["expected_verdict"] == actual["expected_verdict"]
        assert stored["expected_reason"] == actual["expected_reason"]
        assert stored["actual_verdict"] == actual["actual_verdict"]
        assert stored["actual_reason"] == actual["actual_reason"]
        assert stored["passed"] is True
    assert on_disk["summary"] == {"total": 8, "passed": 8, "failed": 0}
    required = {"nan", "inf", "signed_zero", "different_output", "truncated_output",
                "wrong_dtype", "wrong_shape", "stock_fallback_masquerade"}
    assert {entry["id"] for entry in on_disk["entries"]} == required


def test_bf16_scan_handles_a_clean_buffer():
    base = _base()
    assert numerics.scan_nonfinite(base)["kind"] is None


def test_integer_dtype_has_no_finiteness_requirement():
    raw = bytes(range(16))
    reference = numerics.capture(raw, (4, 4), "int8")
    result = numerics.compare(reference, reference, (4, 4), "int8")
    assert result["verdict"] == "PASS"


def test_expected_element_count_can_be_stricter_than_shape():
    base = _base()
    result = numerics.compare(base, base, (4, 4), "bf16", expected_elements=15)
    assert result["reason"] == "ELEMENT_COUNT_MISMATCH"
