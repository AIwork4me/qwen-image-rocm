#!/usr/bin/env python3
"""Canonical Python mirror of gemm_descriptor.hpp for Q30 CPU-side validation.

The GPU harness is the authority for API arguments; this module exists so the
same descriptor can be exercised in host-side tests, CI and the safe runner
without a GPU.  Keep the arithmetic in sync with gemm_descriptor.hpp.
"""

from __future__ import annotations

import argparse
import enum
import json
from dataclasses import dataclass, field
from pathlib import Path


class Layout(str, enum.Enum):
    TN = "tn"
    NN = "nn"


class Code(str, enum.Enum):
    OK = "OK"
    BAD_LAYOUT = "BAD_LAYOUT"
    NON_POSITIVE_DIM = "NON_POSITIVE_DIM"
    DIM_TOO_LARGE = "DIM_TOO_LARGE"
    INTEGER_OVERFLOW = "INTEGER_OVERFLOW"
    BAD_LEADING_DIMENSION = "BAD_LEADING_DIMENSION"
    INNER_DIMENSION_MISMATCH = "INNER_DIMENSION_MISMATCH"
    OUTPUT_STRIDE_EXCEEDS_CAPACITY = "OUTPUT_STRIDE_EXCEEDS_CAPACITY"
    INPUT_STRIDE_EXCEEDS_CAPACITY = "INPUT_STRIDE_EXCEEDS_CAPACITY"
    BUFFER_CAPACITY_TOO_SMALL = "BUFFER_CAPACITY_TOO_SMALL"
    FILE_MISSING = "FILE_MISSING"
    FILE_NOT_REGULAR = "FILE_NOT_REGULAR"
    FILE_SIZE_MISMATCH = "FILE_SIZE_MISMATCH"
    WORKSPACE_NEGATIVE = "WORKSPACE_NEGATIVE"
    WORKSPACE_TOO_LARGE = "WORKSPACE_TOO_LARGE"
    UNSUPPORTED_DTYPE = "UNSUPPORTED_DTYPE"
    UNSUPPORTED_TRANSPOSE = "UNSUPPORTED_TRANSPOSE"


INT32_MAX = 2**31 - 1
MAX_TENSOR_BYTES = 16 * 1024**3
MAX_WORKSPACE_BYTES = 2 * 1024**3


@dataclass
class ProblemSpec:
    M: int
    N: int
    K: int
    layout: Layout = Layout.TN
    workspace_bytes: int = 0
    dtype: str = "bf16"
    compute: str = "f32"
    a_capacity: int = -1
    b_capacity: int = -1
    c_capacity: int = -1


@dataclass
class Descriptor:
    ok: bool
    code: Code
    message: str
    layout: Layout
    M: int
    N: int
    K: int
    m: int = 0
    n: int = 0
    k: int = 0
    a_rows: int = 0
    a_cols: int = 0
    lda: int = 0
    b_rows: int = 0
    b_cols: int = 0
    ldb: int = 0
    c_rows: int = 0
    c_cols: int = 0
    ldc: int = 0
    a_elements: int = 0
    b_elements: int = 0
    c_elements: int = 0
    a_bytes: int = 0
    b_bytes: int = 0
    c_bytes: int = 0
    a_max_index: int = 0
    b_max_index: int = 0
    c_max_index: int = 0
    a_capacity: int = 0
    b_capacity: int = 0
    c_capacity: int = 0
    workspace_bytes: int = 0
    workspace_capacity: int = 0
    transpose_a: bool = False
    transpose_b: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        out = {k: v for k, v in self.__dict__.items() if k != "extra"}
        out["layout"] = self.layout.value
        out["code"] = self.code.value
        return out


def _derive_fail(spec: ProblemSpec, code: Code, msg: str) -> Descriptor:
    return Descriptor(False, code, msg, spec.layout, spec.M, spec.N, spec.K)


def derive(spec: ProblemSpec) -> Descriptor:
    if spec.dtype != "bf16":
        return _derive_fail(spec, Code.UNSUPPORTED_DTYPE, "only bf16 operands are supported")
    if spec.compute != "f32":
        return _derive_fail(spec, Code.UNSUPPORTED_DTYPE, "only f32 accumulation is supported")
    if spec.M <= 0 or spec.N <= 0 or spec.K <= 0:
        return _derive_fail(spec, Code.NON_POSITIVE_DIM, "M, N and K must all be positive")
    if max(spec.M, spec.N, spec.K) > INT32_MAX:
        return _derive_fail(spec, Code.DIM_TOO_LARGE, "M, N or K exceeds int32")
    if spec.workspace_bytes < 0:
        return _derive_fail(spec, Code.WORKSPACE_NEGATIVE, "workspace budget is negative")
    if spec.workspace_bytes > MAX_WORKSPACE_BYTES:
        return _derive_fail(spec, Code.WORKSPACE_TOO_LARGE, "workspace budget exceeds 2 GiB")

    d = Descriptor(True, Code.OK, "ok", spec.layout, spec.M, spec.N, spec.K)
    d.m, d.n, d.k = spec.N, spec.M, spec.K
    if spec.layout == Layout.TN:
        d.transpose_a = True
        d.a_rows, d.a_cols, d.lda = spec.K, spec.N, spec.K
    elif spec.layout == Layout.NN:
        d.transpose_a = False
        d.a_rows, d.a_cols, d.lda = spec.N, spec.K, spec.N
    else:
        return _derive_fail(spec, Code.BAD_LAYOUT, "layout must be TN or NN")
    d.transpose_b = False
    d.b_rows, d.b_cols, d.ldb = spec.K, spec.M, spec.K
    d.c_rows, d.c_cols, d.ldc = spec.N, spec.M, spec.N

    if d.lda < d.a_rows or d.ldb < d.b_rows or d.ldc < d.c_rows:
        return _derive_fail(spec, Code.BAD_LEADING_DIMENSION, "ld smaller than stored rows")
    a_inner = d.a_rows if d.transpose_a else d.a_cols
    b_inner = d.b_cols if d.transpose_b else d.b_rows
    if a_inner != d.k or b_inner != d.k:
        return _derive_fail(spec, Code.INNER_DIMENSION_MISMATCH, "inner dimension is not K")

    d.a_elements = d.a_rows * d.a_cols
    d.b_elements = d.b_rows * d.b_cols
    d.c_elements = d.c_rows * d.c_cols
    for name, elems in (("A", d.a_elements), ("B", d.b_elements), ("C", d.c_elements)):
        if elems * 2 > MAX_TENSOR_BYTES:
            return _derive_fail(spec, Code.DIM_TOO_LARGE, f"{name} bytes exceed 16 GiB")
    d.a_bytes, d.b_bytes, d.c_bytes = d.a_elements * 2, d.b_elements * 2, d.c_elements * 2

    d.a_max_index = (d.a_cols - 1) * d.lda + (d.a_rows - 1)
    d.b_max_index = (d.b_cols - 1) * d.ldb + (d.b_rows - 1)
    d.c_max_index = (d.c_cols - 1) * d.ldc + (d.c_rows - 1)
    d.a_capacity = d.a_elements if spec.a_capacity < 0 else spec.a_capacity
    d.b_capacity = d.b_elements if spec.b_capacity < 0 else spec.b_capacity
    d.c_capacity = d.c_elements if spec.c_capacity < 0 else spec.c_capacity
    if d.a_capacity < d.a_max_index + 1:
        return _derive_fail(spec, Code.INPUT_STRIDE_EXCEEDS_CAPACITY, "A access exceeds capacity")
    if d.b_capacity < d.b_max_index + 1:
        return _derive_fail(spec, Code.INPUT_STRIDE_EXCEEDS_CAPACITY, "B access exceeds capacity")
    if d.c_capacity < d.c_max_index + 1:
        return _derive_fail(spec, Code.OUTPUT_STRIDE_EXCEEDS_CAPACITY, "C access exceeds capacity")
    if d.c_max_index + 1 != d.c_elements:
        return _derive_fail(spec, Code.OUTPUT_STRIDE_EXCEEDS_CAPACITY, "C stride not compact")
    d.workspace_bytes = spec.workspace_bytes
    d.workspace_capacity = spec.workspace_bytes
    return d


def check_file(path: Path, expected_bytes: int) -> tuple[bool, Code, str]:
    p = Path(path)
    if not p.exists():
        return False, Code.FILE_MISSING, f"{p} does not exist"
    if not p.is_file():
        return False, Code.FILE_NOT_REGULAR, f"{p} is not a regular file"
    size = p.stat().st_size
    if size != expected_bytes:
        return False, Code.FILE_SIZE_MISMATCH, f"{p} size={size} expected={expected_bytes}"
    return True, Code.OK, ""


def validate_case(
    *,
    mode: str,
    M: int,
    N: int,
    K: int,
    workspace_mb: int,
    a_path: str | None = None,
    b_path: str | None = None,
    ref_path: str | None = None,
    check_files: bool = False,
) -> tuple[Descriptor, list[dict]]:
    errors: list[dict] = []
    if mode not in ("tn", "nn"):
        d = _derive_fail(ProblemSpec(M, N, K), Code.BAD_LAYOUT, "mode must be tn or nn")
        return d, [{"code": "BAD_LAYOUT", "message": "mode must be tn or nn"}]
    d = derive(
        ProblemSpec(
            M=M, N=N, K=K, layout=Layout(mode), workspace_bytes=int(workspace_mb) << 20
        )
    )
    if not d.ok:
        return d, [{"code": d.code.value, "message": d.message}]
    if check_files:
        # The harness CLI a.bin is the activation (descriptor B); b.bin is the
        # weight (descriptor A).  This order is deliberate and tested.
        checks = [
            ("a", a_path, d.b_bytes),
            ("b", b_path, d.a_bytes),
            ("ref", ref_path, d.c_bytes),
        ]
        for label, path, expected in checks:
            if not path:
                errors.append({"code": "MISSING_FILE", "message": f"{label} path missing"})
                continue
            ok, code, msg = check_file(Path(path), expected)
            if not ok:
                errors.append({"code": code.value, "message": msg})
    return d, errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tn", "nn"], default="tn")
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--workspace-mb", type=int, default=512)
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--ref")
    ap.add_argument("--check-files", action="store_true")
    args = ap.parse_args()
    d, errors = validate_case(
        mode=args.mode,
        M=args.M,
        N=args.N,
        K=args.K,
        workspace_mb=args.workspace_mb,
        a_path=args.a,
        b_path=args.b,
        ref_path=args.ref,
        check_files=args.check_files,
    )
    blob = {"descriptor": d.to_dict(), "errors": errors, "ok": d.ok and not errors}
    print(json.dumps(blob, indent=1, sort_keys=True))
    return 0 if blob["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
