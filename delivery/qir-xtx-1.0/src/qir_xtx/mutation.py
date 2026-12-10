"""Health-check mutation suite (R01.3 evidence generator).

Each mutation is applied to a captured reference output and the *real* verdict is
recomputed; nothing here is a hard-coded expectation.  The suite is exported to
``HEALTH_CHECK_MUTATION_RESULTS.json`` and re-executed by the unit tests, so the
shipped file cannot drift from the code.
"""

from __future__ import annotations

import struct

from . import dispatch as dispatch_module
from . import numerics as numerics_module

SCHEMA = "qir-xtx-health-mutation-results/1"

SHAPE = (4, 4)
DTYPE = "bf16"
BASELINE_VALUES = (1.0, 2.0, 3.0, 4.0,
                   0.5, 0.25, 0.0, -1.0,
                   8.0, 16.0, 0.125, -0.5,
                   5.0, 7.0, 9.0, 11.0)


def bf16_bits(value: float) -> bytes:
    packed = struct.unpack("<I", struct.pack("<f", value))[0]
    return struct.pack("<H", (packed >> 16) & 0xFFFF)


def baseline_capture() -> numerics_module.Capture:
    raw = b"".join(bf16_bits(value) for value in BASELINE_VALUES)
    return numerics_module.capture(raw, SHAPE, DTYPE, finite=True, source="mutation-suite-baseline")


def _with_element(base: numerics_module.Capture, index: int, value: float) -> numerics_module.Capture:
    chunk = bf16_bits(value)
    raw = base.raw[:index * 2] + chunk + base.raw[(index + 1) * 2:]
    return numerics_module.capture(raw, base.shape, base.dtype, finite=base.finite,
                                   source="mutation")


def _with_bits(base: numerics_module.Capture, index: int, bits: int) -> numerics_module.Capture:
    raw = base.raw[:index * 2] + struct.pack("<H", bits) + base.raw[(index + 1) * 2:]
    return numerics_module.capture(raw, base.shape, base.dtype, finite=base.finite,
                                   source="mutation")


def _entry(mutation_id: str, requirement: str, description: str, result: dict,
           expected_verdict: str, expected_reason: str, extra: dict | None = None) -> dict:
    actual_verdict = result.get("verdict")
    actual_reason = result.get("reason")
    passed = actual_verdict == expected_verdict and actual_reason == expected_reason
    entry = {
        "id": mutation_id,
        "requirement": requirement,
        "mutation": description,
        "expected_verdict": expected_verdict,
        "expected_reason": expected_reason,
        "actual_verdict": actual_verdict,
        "actual_reason": actual_reason,
        "passed": passed,
        "checks": result.get("checks"),
        "nonfinite": result.get("nonfinite"),
        "observed_elements": (result.get("observed") or {}).get("elements"),
    }
    if extra:
        entry.update(extra)
    return entry


def run_mutation_suite(generated_at: str | None = None) -> dict:
    base = baseline_capture()
    entries: list[dict] = []

    def compare(candidate):
        return numerics_module.compare(base, candidate, SHAPE, DTYPE)

    # 1. NaN ---------------------------------------------------------------
    nan = _with_bits(base, 5, 0x7FC0)
    entries.append(_entry(
        "nan", "R01.3", "one element replaced by the bf16 NaN pattern (0x7FC0)",
        compare(nan), "FAIL", "NONFINITE_OUTPUT",
        {"expected_nonfinite_kind": "NaN",
         "actual_nonfinite_kind": ((compare(nan).get("nonfinite") or {}).get("candidate") or {}).get("kind")},
    ))

    # 2. Inf ---------------------------------------------------------------
    inf = _with_bits(base, 5, 0x7F80)
    inf_result = compare(inf)
    entries.append(_entry(
        "inf", "R01.3", "one element replaced by the bf16 +Inf pattern (0x7F80)",
        inf_result, "FAIL", "NONFINITE_OUTPUT",
        {"expected_nonfinite_kind": "Inf",
         "actual_nonfinite_kind": ((inf_result.get("nonfinite") or {}).get("candidate") or {}).get("kind")},
    ))

    # 3. Signed zero -------------------------------------------------------
    signed_zero = _with_bits(base, 6, 0x8000)  # +0.0 -> -0.0
    sz_result = compare(signed_zero)
    entries.append(_entry(
        "signed_zero", "R01.3", "the +0.0 element is replaced by -0.0 (only the sign bit changes)",
        sz_result, "FAIL", "SIGNED_ZERO_MISMATCH",
        {"signed_zero_elements": sz_result.get("signed_zero_elements"),
         "other_differences": sz_result.get("other_differences")},
    ))

    # 4. Numerically different output --------------------------------------
    different = _with_bits(base, 0, 0x3F81)  # 1.0 -> 1.0078125 (one bf16 ulp)
    entries.append(_entry(
        "different_output", "R01.3", "one element is one bf16 ulp away from the reference",
        compare(different), "FAIL", "HASH_MISMATCH",
    ))

    # 5. Truncated output --------------------------------------------------
    truncated = numerics_module.capture(base.raw[:-2], SHAPE, DTYPE, finite=True, source="mutation")
    entries.append(_entry(
        "truncated_output", "R01.3", "the last element is dropped from the raw output",
        compare(truncated), "FAIL", "TRUNCATED_OUTPUT",
        {"observed_elements": truncated.element_count},
    ))

    # 6. Wrong dtype -------------------------------------------------------
    wrong_dtype = numerics_module.capture(base.raw, SHAPE, "fp16", finite=True, source="mutation")
    entries.append(_entry(
        "wrong_dtype", "R01.3", "the candidate declares fp16 while bf16 was expected",
        compare(wrong_dtype), "FAIL", "DTYPE_MISMATCH",
    ))

    # 7. Wrong shape -------------------------------------------------------
    wrong_shape = numerics_module.capture(base.raw, (2, 8), DTYPE, finite=True, source="mutation")
    entries.append(_entry(
        "wrong_shape", "R01.3", "the candidate declares shape (2, 8) instead of (4, 4)",
        compare(wrong_shape), "FAIL", "SHAPE_MISMATCH",
    ))

    # 8. Stock fallback masquerading as an optimization hit ----------------
    masquerade_receipt = {
        "claimed": {
            "profile": "PERFORMANCE",
            "solution_id": "synthetic-solution-1",
            "backend": "hipblaslt",
            "signature_key": "a" * 64,
            "library_name": "hipblaslt",
            "library_sha256": "b" * 64,
        },
        "observed": {
            "backend": "stock",
            "algorithm": "rocblas-stock",
            "dispatch_id": "d-1",
            "library_name": "rocblas",
            "library_sha256": "c" * 64,
        },
    }
    dispatch_result = dispatch_module.verify_dispatch_claims(masquerade_receipt)
    entries.append({
        "id": "stock_fallback_masquerade",
        "requirement": "R01.3",
        "mutation": "an optimization is claimed while the runtime observed the stock backend",
        "expected_verdict": "FAIL",
        "expected_reason": "STOCK_FALLBACK_MASQUERADE",
        "actual_verdict": "FAIL" if dispatch_result["status"] == "STOCK_FALLBACK_MASQUERADE" else "PASS",
        "actual_reason": dispatch_result["status"],
        "passed": dispatch_result["status"] == "STOCK_FALLBACK_MASQUERADE",
        "checks": None,
        "nonfinite": None,
        "observed_elements": None,
        "may_claim_optimization": dispatch_result["may_claim_optimization"],
    })

    passed = sum(1 for entry in entries if entry["passed"])
    return {
        "schema": SCHEMA,
        "generated_at": generated_at or "",
        "baseline": {"shape": list(SHAPE), "dtype": DTYPE, "sha256": base.sha256(),
                     "elements": base.element_count},
        "entries": entries,
        "summary": {"total": len(entries), "passed": passed, "failed": len(entries) - passed},
        "note": ("Every expected/actual pair is produced by executing the shipped comparison "
                 "and dispatch verifiers; the suite fails if a mutation is no longer detected."),
    }
