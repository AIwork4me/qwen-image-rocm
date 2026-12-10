"""Numerical self-test with mutation-detectable evidence (R01.3).

A numerical PASS is a statement about *bits*, never about dispatch.  The result
record therefore carries ``dispatch_pass="NOT_VERIFIED"`` and
``numerical_pass_implies_dispatch_pass=False``; the health report keeps the two
layers separate.

Checks performed on every self-test
-----------------------------------
* shape equals the declared shape
* dtype equals the declared dtype
* element count equals the declared count (and byte length is aligned)
* output is finite (NaN/Inf are counted from the bytes, not trusted from a flag)
* the two executions are byte-identical (repeatability)
* the raw-byte sha256 is identical

Signed-zero differences are reported as their own reason so "the images look
the same" can never hide a byte-level difference.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from functools import reduce
from operator import mul

from .errors import GuardError

LAYER = "numerical_selftest"

DTYPE_ITEM_SIZE = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "fp64": 8,
    "int8": 1,
    "uint8": 1,
    "int32": 4,
    "int64": 8,
}

FLOAT_DTYPES = {"bf16", "fp16", "fp32", "fp64"}


@dataclass(frozen=True)
class Capture:
    """One captured operator output plus the shape/dtype it claims."""

    raw: bytes
    shape: tuple
    dtype: str
    finite: bool | None = True
    source: str = "unknown"

    @property
    def item_size(self) -> int:
        return DTYPE_ITEM_SIZE.get(self.dtype, 0)

    @property
    def element_count(self) -> int | None:
        if not self.item_size:
            return None
        return len(self.raw) // self.item_size

    def sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()


def capture(raw: bytes, shape, dtype: str, finite: bool | None = True,
            source: str = "unknown") -> Capture:
    return Capture(raw=bytes(raw), shape=tuple(int(x) for x in shape), dtype=str(dtype),
                   finite=finite, source=source)


def _decode_floats(raw: bytes, dtype: str) -> list[float] | None:
    if dtype not in FLOAT_DTYPES:
        return None
    size = DTYPE_ITEM_SIZE[dtype]
    if len(raw) % size:
        return None
    count = len(raw) // size
    values: list[float] = []
    if dtype == "bf16":
        for index in range(count):
            (bits,) = struct.unpack_from("<H", raw, index * 2)
            (value,) = struct.unpack("<f", struct.pack("<I", bits << 16))
            values.append(value)
        return values
    fmt = {"fp16": "<e", "fp32": "<f", "fp64": "<d"}[dtype]
    for index in range(count):
        (value,) = struct.unpack_from(fmt, raw, index * size)
        values.append(value)
    return values


def scan_nonfinite(capture_: Capture) -> dict:
    """Count NaN and Inf elements directly from the raw bytes."""
    values = _decode_floats(capture_.raw, capture_.dtype)
    if values is None:
        return {
            "decodable": False,
            "nan": None,
            "inf": None,
            "kind": None,
            "note": "dtype has no floating-point representation to scan",
        }
    nan = sum(1 for value in values if math.isnan(value))
    inf = sum(1 for value in values if math.isinf(value))
    if nan and inf:
        kind = "NaN+Inf"
    elif nan:
        kind = "NaN"
    elif inf:
        kind = "Inf"
    else:
        kind = None
    return {"decodable": True, "nan": nan, "inf": inf, "kind": kind}


def _expected_elements(shape, expected_elements: int | None) -> int:
    if expected_elements is not None:
        return int(expected_elements)
    return int(reduce(mul, (int(x) for x in shape), 1))


def compare(reference: Capture, candidate: Capture, expected_shape, expected_dtype: str,
            expected_elements: int | None = None) -> dict:
    """Compare a candidate capture against a reference capture and a declaration."""
    expected_shape = tuple(int(x) for x in expected_shape)
    expected_count = _expected_elements(expected_shape, expected_elements)
    checks: dict[str, bool] = {}

    checks["dtype_matches"] = (
        candidate.dtype == expected_dtype and reference.dtype == expected_dtype
    )
    checks["shape_matches"] = (
        tuple(candidate.shape) == expected_shape and tuple(reference.shape) == expected_shape
    )
    item_size = DTYPE_ITEM_SIZE.get(expected_dtype, 0)
    checks["byte_length_aligned"] = bool(item_size) and (
        len(candidate.raw) % item_size == 0 and len(reference.raw) % item_size == 0
    )
    checks["element_count_matches"] = bool(item_size) and (
        candidate.element_count == expected_count
        and reference.element_count == expected_count
    )

    nonfinite_ref = scan_nonfinite(reference)
    nonfinite_cand = scan_nonfinite(candidate)
    if expected_dtype in FLOAT_DTYPES:
        checks["finite"] = bool(
            nonfinite_ref["decodable"] and nonfinite_cand["decodable"]
            and nonfinite_ref["kind"] is None and nonfinite_cand["kind"] is None
            and reference.finite is not False and candidate.finite is not False
        )
    else:
        checks["finite"] = True  # integer outputs have no NaN/Inf representation
        nonfinite_ref = {"decodable": False, "nan": None, "inf": None, "kind": None}
        nonfinite_cand = {"decodable": False, "nan": None, "inf": None, "kind": None}

    checks["repeatable"] = (
        candidate.raw == reference.raw
        and tuple(candidate.shape) == tuple(reference.shape)
        and candidate.dtype == reference.dtype
    )
    checks["hash_equal"] = candidate.sha256() == reference.sha256()

    signed_zero_elements = 0
    other_differences = 0
    first_difference = None
    if item_size and len(reference.raw) % item_size == 0 and len(candidate.raw) % item_size == 0:
        ref_values = _decode_floats(reference.raw, expected_dtype)
        cand_values = _decode_floats(candidate.raw, expected_dtype)
        count = min(len(reference.raw), len(candidate.raw)) // item_size
        for index in range(count):
            ref_chunk = reference.raw[index * item_size:(index + 1) * item_size]
            cand_chunk = candidate.raw[index * item_size:(index + 1) * item_size]
            if ref_chunk == cand_chunk:
                continue
            if first_difference is None:
                first_difference = index
            if (ref_values is not None and cand_values is not None
                    and ref_values[index] == 0.0 and cand_values[index] == 0.0
                    and math.copysign(1.0, ref_values[index]) != math.copysign(1.0, cand_values[index])):
                signed_zero_elements += 1
            else:
                other_differences += 1

    reason = None
    if not checks["dtype_matches"]:
        reason = "DTYPE_MISMATCH"
    elif not checks["shape_matches"]:
        reason = "SHAPE_MISMATCH"
    elif not checks["byte_length_aligned"]:
        reason = "TRUNCATED_OUTPUT"
    elif not checks["element_count_matches"]:
        candidate_count = candidate.element_count
        reason = ("TRUNCATED_OUTPUT" if candidate_count is not None and candidate_count < expected_count
                  else "ELEMENT_COUNT_MISMATCH")
    elif not checks["finite"]:
        reason = "NONFINITE_OUTPUT"
    elif not checks["hash_equal"]:
        reason = "SIGNED_ZERO_MISMATCH" if signed_zero_elements and not other_differences else "HASH_MISMATCH"
    elif not checks["repeatable"]:
        reason = "REPEATABILITY_FAILURE"
    elif not all(checks.values()):
        reason = "UNCLASSIFIED_FAILURE"

    return {
        "schema": "qir-xtx-numerical-comparison/1",
        "verdict": "PASS" if reason is None else "FAIL",
        "reason": reason,
        "checks": checks,
        "expected": {
            "shape": list(expected_shape),
            "dtype": expected_dtype,
            "elements": expected_count,
        },
        "observed": {
            "shape": list(candidate.shape),
            "dtype": candidate.dtype,
            "elements": candidate.element_count,
            "sha256": candidate.sha256(),
        },
        "reference": {
            "shape": list(reference.shape),
            "dtype": reference.dtype,
            "elements": reference.element_count,
            "sha256": reference.sha256(),
        },
        "nonfinite": {"reference": nonfinite_ref, "candidate": nonfinite_cand},
        "signed_zero_elements": signed_zero_elements,
        "other_differences": other_differences,
        "first_difference_element": first_difference,
        "numerical_pass_implies_dispatch_pass": False,
        "dispatch_pass": "NOT_VERIFIED",
    }


def selftest(run, expected_shape, expected_dtype: str, expected_elements: int | None = None,
             runs: int = 2) -> dict:
    """Execute ``run(i)`` ``runs`` times and verify the output contract.

    ``run`` is a callable taking the run index and returning a :class:`Capture`.
    """
    if runs < 2:
        raise ValueError("repeatability requires at least two runs")
    captures = [run(index) for index in range(runs)]
    first = captures[0]
    last = captures[-1]
    result = compare(first, last, expected_shape, expected_dtype, expected_elements)
    repeatable = all(
        item.raw == first.raw and item.shape == first.shape and item.dtype == first.dtype
        for item in captures[1:]
    )
    result["repeatable"] = repeatable
    result["runs"] = runs
    result["source"] = first.source
    result["numerical_pass"] = result["verdict"] == "PASS"
    if result["verdict"] == "PASS" and not repeatable:
        result["verdict"] = "FAIL"
        result["reason"] = "REPEATABILITY_FAILURE"
    result["checks"]["repeatable"] = repeatable
    return result


def run_selftest(run, expected_shape, expected_dtype: str, expected_elements: int | None = None,
                 runs: int = 2) -> dict:
    """Alias kept for call sites that prefer the explicit name."""
    return selftest(run, expected_shape, expected_dtype, expected_elements, runs)


# ---------------------------------------------------------------------------
# Live torch runner (only used when a HIP device is actually present)
# ---------------------------------------------------------------------------

def torch_cuda_runner(shape=(512, 512), seed: int = 0):
    """Return ``run(i)`` executing a bf16 matmul on the HIP device.

    The runner declares no optimization and no dispatch: it produces the
    reference bits used to check repeatability and finiteness.
    """
    try:
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent
        raise GuardError(LAYER, "GPU_UNAVAILABLE", "torch is not importable",
                         {"error": str(exc)}) from exc
    try:
        available = torch.cuda.is_available()
    except Exception as exc:  # pragma: no cover - environment dependent
        raise GuardError(LAYER, "GPU_UNAVAILABLE", "torch GPU probe failed",
                         {"error": str(exc)}) from exc
    if not available:
        raise GuardError(LAYER, "GPU_UNAVAILABLE", "no HIP device is available for the self-test",
                         {"torch": getattr(torch, "__version__", None)})

    rows, cols = int(shape[0]), int(shape[1])

    def run(index: int) -> Capture:
        # Identical inputs on every run: any output difference is therefore a
        # real repeatability defect, not a different problem.
        torch.manual_seed(seed)
        left = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
        torch.manual_seed(seed + 1000)
        right = torch.randn(cols, rows, device="cuda", dtype=torch.bfloat16)
        product = left @ right
        torch.cuda.synchronize()
        raw = product.view(torch.uint8).cpu().numpy().tobytes()
        finite = bool(torch.isfinite(product).all())
        return capture(raw, tuple(product.shape), "bf16", finite=finite,
                       source="torch.cuda.mm")

    return run
