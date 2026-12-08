"""Compare per-step DiT trajectories saved by qir21_lab."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(t) -> str:
    import torch

    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    import torch

    base_files = sorted(Path(args.base).glob("t*.pt"))
    cand_files = sorted(Path(args.cand).glob("t*.pt"))
    rows = []
    first_divergence = None
    for i, (bp, cp) in enumerate(zip(base_files, cand_files)):
        b = torch.load(bp, map_location="cpu", weights_only=False)
        c = torch.load(cp, map_location="cpu", weights_only=False)
        out_eq = sha(b["out"]) == sha(c["out"])
        x_eq = sha(b["x"]) == sha(c["x"])
        max_abs = None
        if not out_eq:
            diff = (b["out"].float() - c["out"].float()).abs()
            max_abs = float(diff.max())
            if first_divergence is None:
                first_divergence = i
        rows.append(
            {
                "call": i,
                "timestep": float(b["timestep"]),
                "x_bitwise": x_eq,
                "out_bitwise": out_eq,
                "out_sha256_base": sha(b["out"]),
                "out_sha256_candidate": sha(c["out"]),
                "max_abs": max_abs,
            }
        )
    result = {
        "label": args.label,
        "base_dir": args.base,
        "candidate_dir": args.cand,
        "calls_base": len(base_files),
        "calls_candidate": len(cand_files),
        "calls": min(len(base_files), len(cand_files)),
        "all_outputs_bitwise": all(r["out_bitwise"] for r in rows)
        and len(base_files) == len(cand_files)
        and len(base_files) > 0,
        "first_divergence_call": first_divergence,
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(
        "TRAJECTORY",
        args.label,
        result["all_outputs_bitwise"],
        f"{sum(r['out_bitwise'] for r in rows)}/{result['calls']}",
        "first_div",
        first_divergence,
    )
    return 0 if result["all_outputs_bitwise"] else 7


if __name__ == "__main__":
    raise SystemExit(main())
