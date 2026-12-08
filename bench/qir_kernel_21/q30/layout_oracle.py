#!/usr/bin/env python3
"""CPU-only layout / descriptor oracle for Q30.

Pure Python (no torch, no GPU).  It validates the index algebra used by the
C++ harness and documents the two defects found in the first Q30 run:

  1. the old "NN" hipBLASLt descriptor used opB=T.  That contracts
     W(N,K) with X(M,K); it is only dimensionally valid when K==M and even then
     computes W*X, not W*X^T = Y^T.  Its 1.685 ms timing was not an NN GEMM.
  2. an early draft of the corrected harness passed ldc=n (tokens) instead of
     ldc=m (output features).  For M!=N that writes past the output buffer and
     is the direct cause of the W7900 compute-queue wedge.

This is not a substitute for the GPU layout test.  The GPU test is blocked by
the wedged compute queue; see LT_GPU_WEDGE_RCA.md.
"""

from __future__ import annotations

import json
import random
import struct
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "bench" / "results" / "qir-kernel-2.1" / "q30-hipblaslt"


def f32_to_bf16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    lsb = (u >> 16) & 1
    rounded = (u >> 16) + lsb + (1 if (u & 0x7FFF) > 0x8000 else 0)
    return rounded & 0xFFFF


def bf16_to_f32(h: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


def make_case(m: int, n: int, k: int, seed: int = 20261208):
    rng = random.Random(seed)
    x = [f32_to_bf16(rng.uniform(-2.0, 2.0)) for _ in range(m * k)]
    w = [f32_to_bf16(rng.uniform(-2.0, 2.0)) for _ in range(n * k)]
    wt = [0] * (k * n)
    for kk in range(k):
        for nn in range(n):
            wt[kk * n + nn] = w[nn * k + kk]
    ref = [[0.0] * n for _ in range(m)]
    for mm in range(m):
        for nn in range(n):
            ref[mm][nn] = sum(
                bf16_to_f32(x[mm * k + kk]) * bf16_to_f32(w[nn * k + kk])
                for kk in range(k)
            )
    return x, w, wt, ref


def cm(buf, ld, i, j):
    return buf[i + j * ld]


def contract(op_a, a, lda, rows_a, cols_a, op_b, b, ldb, rows_b, cols_b):
    """Column-major contraction, with explicit shape checks."""
    am, ak = (cols_a, rows_a) if op_a == "T" else (rows_a, cols_a)
    bk, bn = (cols_b, rows_b) if op_b == "T" else (rows_b, cols_b)
    if ak != bk:
        raise ValueError(f"inner dimension mismatch: {am}x{ak} * {bk}x{bn}")
    out = [[0.0] * bn for _ in range(am)]
    for i in range(am):
        for j in range(bn):
            s = 0.0
            for p in range(ak):
                ai = (p, i) if op_a == "T" else (i, p)
                bi = (j, p) if op_b == "T" else (p, j)
                s += bf16_to_f32(cm(a, lda, ai[0], ai[1])) * bf16_to_f32(
                    cm(b, ldb, bi[0], bi[1])
                )
            out[i][j] = s
    return out


def max_rel(got, ref):
    worst = 0.0
    for row_g, row_r in zip(got, ref):
        for g, r in zip(row_g, row_r):
            worst = max(worst, abs(g - r) / (abs(r) + 1.0))
    return worst


def to_row_major(y_cm_nm, m, n):
    """col-major N x M result -> row-major M x N tensor bytes."""
    return [[y_cm_nm[j][i] for j in range(n)] for i in range(m)]


def main() -> int:
    cases = []
    for tag, m, n, k in (("square", 64, 64, 64), ("nonsquare", 48, 40, 56)):
        x, w, wt, ref = make_case(m, n, k)
        # column-major views of the row-major buffers:
        #   W (N,K) row-major -> K x N col-major
        #   W' (K,N) row-major -> N x K col-major
        #   X (M,K) row-major -> K x M col-major
        w_cm = (k, n)
        wt_cm = (n, k)
        x_cm = (k, m)

        # rocBLAS/hipBLASLt result is col-major N x M => row-major Y (M,N)
        tn = to_row_major(contract("T", w, k, *w_cm, "N", x, k, *x_cm), m, n)
        cases.append(
            {
                "case": f"{tag}_tn_correct",
                "expected": "Y = X W^T",
                "max_rel_err": max_rel(tn, ref),
                "pass": max_rel(tn, ref) < 2e-2,
            }
        )
        nn = to_row_major(contract("N", wt, n, *wt_cm, "N", x, k, *x_cm), m, n)
        cases.append(
            {
                "case": f"{tag}_nn_correct",
                "expected": "Y = X W' where W'=W^T",
                "max_rel_err": max_rel(nn, ref),
                "pass": max_rel(nn, ref) < 2e-2,
            }
        )

        # old Q30 NN: matB(K,M) with opB=T -> op(B)=M x K; W is N x K.
        try:
            bug = to_row_major(contract("N", wt, n, *wt_cm, "T", x, k, *x_cm), m, n)
            cases.append(
                {
                    "case": f"{tag}_old_nn_opb_T",
                    "expected": "Y",
                    "max_rel_err_vs_Y": max_rel(bug, ref),
                    "diagnosis": (
                        "opB=T contracts W(N,K) with X(M,K): invalid unless K==M; "
                        "for K==M it computes W*X, not W*X^T"
                    ),
                    "detected": max_rel(bug, ref) > 2e-2,
                    "pass": False,
                }
            )
        except ValueError as exc:
            cases.append(
                {
                    "case": f"{tag}_old_nn_opb_T",
                    "expected": "Y",
                    "error": str(exc),
                    "diagnosis": "invalid contraction unless K==M",
                    "detected": True,
                    "pass": False,
                }
            )

        # old harness draft: ldc = n (tokens) instead of m (output features).
        # Any ldc != m makes the column stride disagree with the compact m*n
        # output allocation.  ldc > m pads and writes past the buffer;
        # ldc < m overlaps columns.
        ldc_wrong = n
        required = max(m, ldc_wrong) * n
        oob = max(0, required - m * n)
        cases.append(
            {
                "case": f"{tag}_old_ldc_equals_tokens",
                "expected": "Y",
                "ldc_used": ldc_wrong,
                "ldc_required": m,
                "additional_elements_beyond_buffer": oob,
                "diagnosis": "ldc must equal m=output_features for the compact allocation",
                "applicable": ldc_wrong != m,
                "detected": ldc_wrong != m,
                "pass": False,
            }
        )

        # mutation: stale weight, i.e. NN requested but W not pre-transposed
        try:
            stale = to_row_major(contract("N", w, k, *w_cm, "N", x, k, *x_cm), m, n)
            cases.append(
                {
                    "case": f"{tag}_stale_weight_not_transposed",
                    "expected": "Y",
                    "max_rel_err": max_rel(stale, ref),
                    "detected": max_rel(stale, ref) > 2e-2,
                    "pass": False,
                }
            )
        except ValueError as exc:
            cases.append(
                {
                    "case": f"{tag}_stale_weight_not_transposed",
                    "expected": "Y",
                    "error": str(exc),
                    "detected": True,
                    "pass": False,
                }
            )

        # mutation: wrong BF16 -> FP16 storage.  Most BF16 values are exactly
        # representable in FP16, so use a value outside FP16's range to prove
        # the dtype change is detected rather than silently accepted.
        big_bf16 = f32_to_bf16(1.0e30)
        try:
            f16 = struct.unpack("<e", struct.pack("<e", bf16_to_f32(big_bf16)))[0]
            back = f32_to_bf16(f16)
            detected = back != big_bf16
            detail = {"roundtrip_bf16_bits": back}
        except OverflowError:
            detected = True
            detail = {"overflow_to_inf": True}
        cases.append(
            {
                "case": f"{tag}_dtype_bf16_to_fp16_changes_bits",
                "expected": "detect dtype change",
                "bf16_bits": big_bf16,
                **detail,
                "detected": detected,
                "pass": False,
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    correct = [c for c in cases if "correct" in c["case"]]
    mutations = [c for c in cases if "correct" not in c["case"]]
    payload = {
        "oracle": "pure_python_fp64_with_bf16_operands",
        "gpu_executed": False,
        "note": (
            "CPU index algebra only; validates descriptor mapping and the NN "
            "retraction. Not a substitute for the GPU layout test, which is "
            "blocked by the wedged compute queue."
        ),
        "cases": cases,
        "all_correct_cases_pass": all(c["pass"] for c in correct),
        "all_mutations_detected": all(
            c["detected"] for c in mutations if c.get("applicable", True)
        ),
    }
    (OUT / "LT_LAYOUT_ORACLE.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload, indent=1))
    return 0 if payload["all_correct_cases_pass"] and payload["all_mutations_detected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
