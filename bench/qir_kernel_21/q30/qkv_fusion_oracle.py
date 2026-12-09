#!/usr/bin/env python3
"""CPU algebra oracle for the BF16 QKV fusion candidate.

It proves the concat/split and weight-bit identity.  It does not claim that the
GPU N=12288 kernel is bitwise equal to the three N=4096 kernels; that requires
the physical GPU run, which is blocked.
"""

from __future__ import annotations

import hashlib
import json
import random
import struct
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "bench" / "results" / "qir-kernel-2.1" / "q30-hipblaslt"


def bf16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    lsb = (u >> 16) & 1
    return ((u >> 16) + lsb + (1 if (u & 0x7FFF) > 0x8000 else 0)) & 0xFFFF


def f32(h: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


def sha_bits(vals) -> str:
    h = hashlib.sha256()
    for v in vals:
        h.update(struct.pack("<H", v))
    return h.hexdigest()


def main() -> int:
    m, n, k = 48, 40, 56
    rng = random.Random(20261208)
    x = [bf16(rng.uniform(-2, 2)) for _ in range(m * k)]
    wq = [bf16(rng.uniform(-2, 2)) for _ in range(n * k)]
    wk = [bf16(rng.uniform(-2, 2)) for _ in range(n * k)]
    wv = [bf16(rng.uniform(-2, 2)) for _ in range(n * k)]
    wf = wq + wk + wv
    # three separate projections: same K order per output column
    def gemm(xv, wv, ncols):
        out = []
        for mm in range(m):
            row = []
            for nn in range(ncols):
                s = 0.0
                for kk in range(k):
                    s += f32(xv[mm * k + kk]) * f32(wv[nn * k + kk])
                row.append(bf16(s))
            out.extend(row)
        return out

    sep_q = gemm(x, wq, n)
    sep_k = gemm(x, wk, n)
    sep_v = gemm(x, wv, n)
    fused = gemm(x, wf, 3 * n)

    def part(p):
        return [fused[mm * 3 * n + p * n + j] for mm in range(m) for j in range(n)]

    concat_bits_equal = sha_bits(wf[: n * k]) == sha_bits(wq) and sha_bits(
        wf[n * k : 2 * n * k]
    ) == sha_bits(wk) and sha_bits(wf[2 * n * k :]) == sha_bits(wv)
    split_ok = part(0) == sep_q and part(1) == sep_k and part(2) == sep_v
    # wrong split: shift the Q/K/V boundaries; must not match
    wrong = [fused[mm * 3 * n + j] for mm in range(m) for j in range(3 * n)]
    wrong_split = wrong[0 : m * n] != sep_q
    payload = {
        "oracle": "cpu_bf16_operands_fp32_accum_single_round",
        "gpu_executed": False,
        "M": m,
        "N_single": n,
        "N_fused": 3 * n,
        "K": k,
        "weight_concat_bits_equal": concat_bits_equal,
        "qkv_sha256": {
            "q": sha_bits(wq),
            "k": sha_bits(wk),
            "v": sha_bits(wv),
            "fused": sha_bits(wf),
        },
        "separate_vs_fused_bitwise_cpu": split_ok,
        "wrong_split_detected": wrong_split,
        "note": (
            "CPU order is identical per output column; the GPU may choose a different "
            "tile/reduction for N=12288, so this is not an EXACT admission receipt for "
            "the model. It is the algebra/weight identity check."
        ),
        "verdict": "ALGEBRA_PASS_GPU_EXACT_NOT_RUN",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "BF16_FUSED_QKV_CPU_ORACLE.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload, indent=1))
    return 0 if concat_bits_equal and split_ok and wrong_split else 1


if __name__ == "__main__":
    raise SystemExit(main())
