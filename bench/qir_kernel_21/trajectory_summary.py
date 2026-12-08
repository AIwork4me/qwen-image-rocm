"""Compare all traced A/B/C/D trajectories and summarize Q26."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SRC = Path("/work/qir21/compose")
OUT = Path("/work/qwen-image-rocm/bench/results/qir-kernel-2.1/q26_trajectory")


def sha(t):
    import torch

    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def compare(base_dir: Path, cand_dir: Path, label: str):
    import torch

    bfiles = sorted(base_dir.glob("t*.pt"))
    cfiles = sorted(cand_dir.glob("t*.pt"))
    rows = []
    first = None
    for i, (bp, cp) in enumerate(zip(bfiles, cfiles)):
        b = torch.load(bp, map_location="cpu", weights_only=False)
        c = torch.load(cp, map_location="cpu", weights_only=False)
        ob = sha(b["out"])
        oc = sha(c["out"])
        eq = ob == oc
        if not eq and first is None:
            first = i
        rows.append(
            {
                "call": i,
                "timestep": float(b["timestep"]),
                "x_bitwise": sha(b["x"]) == sha(c["x"]),
                "out_bitwise": eq,
                "base_hash": ob,
                "cand_hash": oc,
            }
        )
    return {
        "label": label,
        "base_dir": str(base_dir),
        "candidate_dir": str(cand_dir),
        "calls": min(len(bfiles), len(cfiles)),
        "calls_base": len(bfiles),
        "calls_candidate": len(cfiles),
        "all_outputs_bitwise": bool(rows)
        and all(r["out_bitwise"] for r in rows)
        and len(bfiles) == len(cfiles),
        "first_divergence_call": first,
        "rows": rows,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    lines = []
    for tagdir in sorted(SRC.glob("T0*")):
        arms = {}
        for arm in ("baseline", "gemm_only", "vae_only", "combined"):
            d = tagdir / arm / "trace"
            if d.exists() and any(d.glob("t*.pt")):
                arms[arm] = d
        if "baseline" not in arms:
            continue
        tag = tagdir.name
        meta = json.loads((tagdir / "meta.json").read_text())
        for arm, d in arms.items():
            if arm == "baseline":
                continue
            r = compare(arms["baseline"], d, f"{tag}:A_vs_{arm}")
            r["resolution"] = f"{meta['args']['width']}x{meta['args']['height']}"
            r["steps"] = meta["args"]["steps"]
            r["arm"] = arm
            results.append(r)
            for row in r["rows"]:
                lines.append({"tag": tag, **row, "compare_arm": arm})
    summary = {
        "mission": "QIR-KERNEL-2.1",
        "work_package": "Q26.2",
        "comparisons": len(results),
        "all_trajectories_bitwise": all(r["all_outputs_bitwise"] for r in results),
        "details": results,
    }
    (OUT / "TRAJECTORY_SUMMARY.json").write_text(json.dumps(summary, indent=1))
    with open(OUT / "TRAJECTORY_HASHES.jsonl", "w") as f:
        for row in lines:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    print(
        "TRAJECTORIES",
        len(results),
        "bitwise",
        summary["all_trajectories_bitwise"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
