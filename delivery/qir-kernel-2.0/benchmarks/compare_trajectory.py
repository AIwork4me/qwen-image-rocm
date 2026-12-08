#!/usr/bin/env python3
"""Bitwise comparison of two QIR trace directories (one .pt per DiT call)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def _hash(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("candidate")
    ap.add_argument("--out", default="evidence/DIT_TRAJECTORY_BITWISE.json")
    a = ap.parse_args()
    base = sorted(Path(a.base).glob("t*.pt"))
    cand = sorted(Path(a.candidate).glob("t*.pt"))
    if len(base) != len(cand):
        raise SystemExit(f"trace count mismatch: base={len(base)} cand={len(cand)}")
    rows = []
    all_exact = True
    for pb, pc in zip(base, cand):
        rb = torch.load(pb, map_location="cpu", weights_only=False)
        rc = torch.load(pc, map_location="cpu", weights_only=False)
        out_b, out_c = rb["out"], rc["out"]
        if isinstance(out_b, torch.Tensor):
            exact = bool(torch.equal(out_b, out_c))
            md = 0.0 if exact else (out_b.float() - out_c.float()).abs().max().item()
            rows.append(
                {
                    "call": int(rb["idx"]),
                    "timestep": float(rb["timestep"]),
                    "out_shape": list(out_b.shape),
                    "out_sha256_base": _hash(out_b),
                    "out_sha256_candidate": _hash(out_c),
                    "bitwise": exact,
                    "max_abs": md,
                    "x_bitwise": bool(torch.equal(rb["x"], rc["x"])),
                }
            )
            all_exact = all_exact and exact
        else:
            rows.append(
                {
                    "call": int(rb["idx"]),
                    "bitwise": False,
                    "measurement_status": "non-tensor output",
                }
            )
            all_exact = False
    verdict = {
        "base_dir": str(a.base),
        "candidate_dir": str(a.candidate),
        "calls": len(rows),
        "all_outputs_bitwise": all_exact,
        "rows": rows,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=2))
    print(json.dumps({"calls": len(rows), "all_outputs_bitwise": all_exact}))
    return 0 if all_exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
