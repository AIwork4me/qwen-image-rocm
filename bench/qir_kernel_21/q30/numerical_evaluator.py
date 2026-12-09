#!/usr/bin/env python3
"""Fail-closed CPU raw-byte comparator for Q30 evaluator assurance.  # noqa: E501

The GPU comparator in cross_library.cpp follows the same contract: an API or
readback failure is COMPARISON_EXECUTION_FAILED, never diffs=0/EXACT.  This CPU
implementation is the independent oracle used by CI and fault-injection tests.
It compares raw BF16 bytes, not approximate math.
"""

# ruff: noqa: E501


from __future__ import annotations

import math
import struct
from dataclasses import asdict, dataclass


class ComparisonExecutionFailed(RuntimeError):
    pass


@dataclass
class ComparatorResult:
    execution_status: str = "COMPARISON_OK"
    reference_valid: bool = False
    candidate_valid: bool = False
    compared_element_count: int = 0
    expected_element_count: int = 0
    different_element_count: int = 0
    max_abs_error: float | None = None
    nonfinite_count: int = 0
    raw_byte_equal: bool = False
    repeat_equal: bool | None = None
    error_stage: str = "none"
    error_code: str = "NONE"
    error_message: str = ""
    dtype: str = "bf16"

    @property
    def exact_allowed(self) -> bool:
        return (
            self.execution_status == "COMPARISON_OK"
            and self.reference_valid
            and self.candidate_valid
            and self.expected_element_count > 0
            and self.compared_element_count == self.expected_element_count
            and self.raw_byte_equal
            and self.nonfinite_count == 0
        )

    def to_dict(self) -> dict:
        out = asdict(self)
        out["exact_allowed"] = self.exact_allowed
        return out


def _fail(stage: str, code: str, msg: str, *, expected: int = 0, dtype: str = "bf16") -> ComparatorResult:
    return ComparatorResult(
        execution_status="COMPARISON_EXECUTION_FAILED",
        expected_element_count=expected,
        error_stage=stage,
        error_code=code,
        error_message=msg,
        dtype=dtype,
    )


def bf16_to_float(h: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


def _as_bf16_words(blob: bytes, dtype: str) -> list[int]:
    if dtype != "bf16":
        raise ValueError(f"unsupported dtype {dtype}")
    if len(blob) % 2:
        raise ValueError("bf16 buffer length must be even")
    return list(struct.unpack(f"<{len(blob) // 2}H", blob))


def compare_raw_bytes(
    reference: bytes,
    candidate: bytes,
    *,
    dtype: str = "bf16",
    expected_element_count: int | None = None,
    fault: str | None = None,
) -> ComparatorResult:
    """Compare raw buffers with an explicit, fail-closed state machine.

    fault is a test hook that injects a failure at a specific stage.  Any fault
    returns COMPARISON_EXECUTION_FAILED; it can never produce EXACT.
    """
    if dtype != "bf16":
        return _fail("validate", "UNSUPPORTED_DTYPE", f"dtype={dtype}", dtype=dtype)
    if not isinstance(reference, (bytes, bytearray)) or not isinstance(candidate, (bytes, bytearray)):
        return _fail("validate", "BUFFER_TYPE_INVALID", "buffers must be bytes")
    if len(reference) % 2 or len(candidate) % 2:
        return _fail("validate", "ODD_BYTE_LENGTH", "bf16 buffers must have even length", dtype=dtype)
    ref_n = len(reference) // 2
    cand_n = len(candidate) // 2
    expected = ref_n if expected_element_count is None else int(expected_element_count)
    if expected <= 0:
        return _fail("validate", "EMPTY_COMPARE", "expected element count is zero", expected=expected)
    if ref_n != expected:
        return _fail(
            "validate",
            "REFERENCE_LENGTH_MISMATCH",
            f"reference elements={ref_n} expected={expected}",
            expected=expected,
        )
    if cand_n != expected:
        return _fail(
            "validate",
            "CANDIDATE_LENGTH_MISMATCH",
            f"candidate elements={cand_n} expected={expected}",
            expected=expected,
        )

    faults = {
        "alloc": ("hipMalloc", "ALLOC_FAILED"),
        "init": ("hipMemset", "INIT_FAILED"),
        "launch": ("kernel_launch", "COMPARATOR_LAUNCH_FAILED"),
        "sync": ("stream_sync", "COMPARATOR_SYNC_FAILED"),
        "readback": ("readback", "READBACK_FAILED"),
        "partial_readback": ("readback", "PARTIAL_READBACK"),
    }
    if fault is not None:
        if fault not in faults:
            return _fail("fault_injection", "UNKNOWN_FAULT", fault, expected=expected)
        stage, code = faults[fault]
        return _fail(stage, code, f"injected {fault} fault", expected=expected)

    ref_words = _as_bf16_words(bytes(reference), dtype)
    cand_words = _as_bf16_words(bytes(candidate), dtype)
    diffs = 0
    max_abs = 0.0
    nonfinite = 0
    for a, b in zip(ref_words, cand_words):
        fa, fb = bf16_to_float(a), bf16_to_float(b)
        if not math.isfinite(fa) or not math.isfinite(fb):
            nonfinite += 1
        if a != b:
            diffs += 1
            d = abs(fa - fb)
            if math.isfinite(d) and d > max_abs:
                max_abs = d
    return ComparatorResult(
        reference_valid=True,
        candidate_valid=True,
        compared_element_count=expected,
        expected_element_count=expected,
        different_element_count=diffs,
        max_abs_error=0.0 if diffs == 0 else max_abs,
        nonfinite_count=nonfinite,
        raw_byte_equal=diffs == 0 and nonfinite == 0,
        repeat_equal=diffs == 0 and nonfinite == 0,
        dtype=dtype,
    )


def compare_repeat(first: bytes, second: bytes, **kw) -> ComparatorResult:
    return compare_raw_bytes(first, second, **kw)


def ulp_difference_bf16(a: int, b: int) -> int:
    """Ordered BF16 ULP distance (monotonic over sign/magnitude)."""
    def key(x: int) -> int:
        return x if x < 0x8000 else 0x10000 - x

    return abs(key(a) - key(b))


def mutation_cases() -> list[tuple[str, callable]]:
    # Finite reference for the normal model-workload contract.
    reference = struct.pack("<8H", 0x3F80, 0x4000, 0x0000, 0x8000, 0x3F82, 0xC000, 0x3F81, 0x0001)
    nonfinite = struct.pack("<4H", 0x7FC0, 0x7F80, 0xFF80, 0x3F80)

    def one_element_diff() -> ComparatorResult:
        cand = bytearray(reference)
        cand[0] ^= 0x0001
        return compare_raw_bytes(reference, bytes(cand), expected_element_count=8)

    def pos_neg_zero() -> ComparatorResult:
        cand = bytearray(reference)
        # swap positive zero at index 2 with negative zero
        cand[4:6] = struct.pack("<H", 0x8000)
        return compare_raw_bytes(reference, bytes(cand), expected_element_count=8)

    def nan_payload() -> ComparatorResult:
        cand = bytearray(nonfinite)
        cand[0:2] = struct.pack("<H", 0x7FC1)
        return compare_raw_bytes(nonfinite, bytes(cand), expected_element_count=4)

    def inf_payload() -> ComparatorResult:
        cand = bytearray(nonfinite)
        cand[2:4] = struct.pack("<H", 0xFF80)
        return compare_raw_bytes(nonfinite, bytes(cand), expected_element_count=4)

    def nonfinite_identity_rejected() -> ComparatorResult:
        return compare_raw_bytes(nonfinite, nonfinite, expected_element_count=4)

    def wrong_dtype() -> ComparatorResult:
        return compare_raw_bytes(reference, reference, dtype="fp16")

    def short_candidate() -> ComparatorResult:
        return compare_raw_bytes(reference, reference[:-2], expected_element_count=8)

    def short_expected() -> ComparatorResult:
        return compare_raw_bytes(reference, reference, expected_element_count=9)

    def same_bytes() -> ComparatorResult:
        return compare_raw_bytes(reference, reference, expected_element_count=8)

    return [
        ("identical_bytes", same_bytes),
        ("single_element_diff", one_element_diff),
        ("positive_vs_negative_zero", pos_neg_zero),
        ("nan_payload_diff", nan_payload),
        ("inf_sign_diff", inf_payload),
        ("nonfinite_identity_rejected", nonfinite_identity_rejected),
        ("wrong_dtype", wrong_dtype),
        ("short_candidate_buffer", short_candidate),
        ("expected_count_mismatch", short_expected),
    ]


if __name__ == "__main__":
    import json

    out = {}
    for name, fn in mutation_cases():
        out[name] = fn().to_dict()
    for fault in ("alloc", "init", "launch", "sync", "readback", "partial_readback"):
        out[f"fault_{fault}"] = compare_raw_bytes(b"\x00\x00", b"\x00\x00", expected_element_count=1, fault=fault).to_dict()
    print(json.dumps(out, indent=1, sort_keys=True))
