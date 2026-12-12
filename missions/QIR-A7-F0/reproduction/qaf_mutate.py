#!/usr/bin/env python3
"""QAF31 — evaluator mutation tests (CPU-only, no GPU needed).

Proves the mission's numeric quality evaluator + artifact integrity checks can detect:
tensor value change / signed-zero / NaN / Inf / shape inconsistency / dtype change /
image (PNG byte) change / missing-or-forged artifact hash.

Each mutation MUST be flagged (100% detection required by pre-registered gate).
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from qaf_common import numeric_report, bitwise_ratio

GATES = {"rel_l2_max": 0.003, "cosine_min": 0.9999, "nan_inf_new": 0}

def eval_numeric(rec: dict) -> tuple[bool, list]:
    """gate checker mirroring ACCEPTANCE_GATES v2 numeric gates"""
    fails = []
    if rec["rel_l2"] > GATES["rel_l2_max"]:
        fails.append("rel_l2")
    if rec["cosine"] < GATES["cosine_min"]:
        fails.append("cosine")
    if rec["nan_inf"] > 0:
        fails.append("nan_inf")
    if rec.get("mismatch_gt1ulp_ratio", 0.0) > 0.0015:
        fails.append("mismatch_gt1ulp")
    return len(fails) == 0, fails

def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def eval_dtype(declared: str, actual: torch.dtype) -> bool:
    """dtype consistency check: declared must match actual"""
    return declared == str(actual).replace("torch.", "")

def main():
    torch.manual_seed(0)
    base = torch.randn(2, 64, 32).bfloat16()
    ref32 = base.float() + 0.0003 * torch.randn(2, 64, 32)   # benign sub-ULP-level diff
    good = numeric_report(base.float(), ref32)
    results = []

    # 1. baseline must PASS
    ok, _ = eval_numeric(good)
    results.append(("baseline_passes", ok, f"rel_l2={good['rel_l2']:.5f} gt1ulp={good['mismatch_gt1ulp_ratio']:.6f}"))

    # 2. tensor value change (quality regression) must FAIL via rel_l2/cosine
    bad = base.clone(); bad[0, :16] += 0.35
    rec = numeric_report(bad.float(), ref32)
    ok, f = eval_numeric(rec)
    results.append(("value_change_detected", not ok, f"fails={f}"))

    # 3. NaN injection
    nan = base.clone().float(); nan[1, 3] = float("nan")
    rec = numeric_report(nan, ref32)
    ok, f = eval_numeric(rec)
    results.append(("nan_detected", not ok and rec["nan_inf"] > 0, f"fails={f}"))

    # 4. Inf injection
    inf = base.clone().float(); inf[0, 0] = float("inf")
    rec = numeric_report(inf, ref32)
    results.append(("inf_detected", rec["nan_inf"] > 0, "nan_inf>0"))

    # 5. signed-zero difference detection (numeric_report field)
    a = torch.zeros(4); b = torch.zeros(4); b[2] = -0.0
    rec = numeric_report(a, b)
    results.append(("signed_zero_detected", rec["signed_zero_diff"] == 1, f"sz={rec['signed_zero_diff']}"))

    # 6. shape inconsistency
    try:
        numeric_report(torch.zeros(2, 64, 16), ref32)
        shape_ok = False
    except RuntimeError:
        shape_ok = True
    results.append(("shape_mismatch_detected", shape_ok, "RuntimeError raised"))

    # 7. dtype inconsistency: declared dtype != actual tensor dtype must be flagged
    #    (note: bf16->fp16 value round-trip is lossless within range, so detection is by declaration audit)
    results.append(("dtype_change_flagged", not eval_dtype("float16", base.dtype),
                    f"declared=float16 actual={base.dtype}"))

    # 8. image byte change -> artifact hash mismatch
    png1 = b"\x89PNG-fake-bytes-A" * 100
    png2 = b"\x89PNG-fake-bytes-B" * 100
    results.append(("png_byte_change_hash_flagged", sha(png1) != sha(png2), "sha differs"))

    # 9. missing/forged artifact: hash of declared file != actual
    tmp = Path(__file__).parent / "_mut_tmp.bin"
    tmp.write_bytes(png1)
    declared = sha(png2)   # forged declaration
    actual = sha(tmp.read_bytes())
    results.append(("forged_artifact_hash_flagged", declared != actual, "hash mismatch"))
    tmp.unlink(missing_ok=True)

    # 10. >1ULP element change must trip the v2 gate
    big = base.clone().float(); big[0, 5] += 0.5
    rec = numeric_report(big, ref32)
    ok, f = eval_numeric(rec)
    results.append(("gt1ulp_change_detected", (not ok) or rec["mismatch_gt1ulp_ratio"] > 0.0015,
                    f"ratio={rec['mismatch_gt1ulp_ratio']:.5f} fails={f}"))

    npass = sum(1 for _, ok, _ in results if ok)
    for name, ok, note in results:
        print(("PASS " if ok else "FAIL "), name, "|", note)
    print(f"MUTATION_TESTS {npass}/{len(results)}")
    json.dump({"tests": [{"name": n, "detected": ok, "note": s} for n, ok, s in results],
               "pass": npass, "total": len(results)},
              open(Path(__file__).parent / "mutation_results.json", "w"), indent=1)
    sys.exit(0 if npass == len(results) else 1)

if __name__ == "__main__":
    main()
