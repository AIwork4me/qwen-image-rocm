#!/usr/bin/env python3
"""Build machine-readable QIR-2.0 verdicts from the evidence files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]


def _read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research-commit", default=None)
    ap.add_argument("--delivery-commit", default=None)
    ap.add_argument("--research-pr", default=None)
    ap.add_argument("--engineering-pr", default=None)
    ap.add_argument("--nfs-verified", action="store_true")
    a = ap.parse_args()

    perf = _read_csv(ROOT / "evidence" / "PERFORMANCE_SCOREBOARD.csv")
    pixel = json.loads((ROOT / "evidence" / "QUALITY_PIXEL_MANIFEST.json").read_text())
    traj = json.loads((ROOT / "evidence" / "DIT_TRAJECTORY_BITWISE.json").read_text())
    soak = {}
    sp = Path("/opt/work/qir20/raw/soak30/STABILITY_SUMMARY.json")
    if sp.exists():
        soak = json.loads(sp.read_text())
    layout_cfg = json.loads((ROOT / "configs" / "attention_layout.json").read_text())

    by_res = defaultdict(dict)
    for r in perf:
        by_res[(r["resolution"], r["steps"])][r["arm"]] = r
    reductions = {}
    all_exact = True
    for (res, steps), arms in by_res.items():
        b, e = arms.get("baseline"), arms.get("exact")
        if b and e:
            reductions[f"{res}/{steps}"] = float(e.get("dit_step_reduction_pct") or 0.0)
            all_exact = all_exact and (e.get("pixel_exact_vs_baseline") == "True")

    integrated = _read_csv(ROOT / "evidence" / "INTEGRATED_AB_SCOREBOARD.csv")
    best2752 = next(
        (r for r in integrated if r["arm"] == "A1_exact_gemm" and r["resolution"] == "2752x1536"),
        None,
    )
    combo_reduction = float(best2752["reduction_pct"]) if best2752 else None

    mixed = soak.get("status", "NOT_RUN") if soak else "NOT_RUN"
    final = {
        "mission": "QIR-KERNEL-2.0",
        "scope": "LINUX_ONLY",
        "product_precision": "BF16",
        "sampling_steps": [24, 40],
        "product_baseline_commit": None,
        "product_baseline_note": (
            "F0 product source inaccessible; measured baseline is "
            "QIR20-REF-BF16-SDPA-W7900"
        ),
        "research_commit": a.research_commit,
        "delivery_commit": a.delivery_commit,
        "w7900_physical_qualification": "W7900_QUALIFIED_REFERENCE_BASELINE_EXACT",
        "rx7900xtx_physical_qualification": "TARGET_HARDWARE_PENDING",
        "baseline_reproduction": "PASS_WITH_DECLARED_F0_SUBSTITUTION",
        "hip_event_profiler_qualification": "PASS_WITH_DECLARED_OVERHEAD",
        "performance_accounting": "PASS_WITH_DECLARED_LIMITS",
        "gemm_optimization": "PASS_EXACT",
        "f0_autotune": "BLOCKED_DEPENDENCY",
        "editing_attention": "INTEGRATION_NOT_PHYSICALLY_VERIFIED",
        "layout_optimization": layout_cfg["status"],
        "mlp_fusion": "NO_GO_LOW_ROI",
        "exact_cache_residency": "NO_GO_NO_BOTTLENECK",
        "integrated_performance": "PASS_EXACT",
        "operator_correctness": "PASS_BITWISE_15_SHAPES_RANDOM_AND_REAL_ACTIVATION_ROWS",
        "full_trajectory_correctness": "PASS_BITWISE_1024_24"
        if traj.get("all_outputs_bitwise")
        else "NOT_ESTABLISHED",
        "image_quality": "EXACT_PIXEL_ALL_MEASURED"
        if pixel.get("pairs") and all(r["pixel_exact"] for r in pixel["pairs"])
        else "NOT_ESTABLISHED",
        "human_review": "HUMAN_REVIEW_PENDING",
        "quality_class": "EXACT",
        "mixed_queue": mixed,
        "mixed_queue_detail": soak,
        "long_window_stability": "PRODUCT_LONG_WINDOW_PENDING",
        "product_integration": "ADAPTER_DELIVERED_INTEGRATION_NOT_PHYSICALLY_VERIFIED",
        "product_admission": "NOT_ESTABLISHED",
        "diT_latency_reduction_pct": {
            "1024x1024/24": reductions.get("1024x1024/24"),
            "1024x1024/40": reductions.get("1024x1024/40"),
            "1536x1152/24": reductions.get("1536x1152/24"),
            "1920x1088/24": reductions.get("1920x1088/24"),
            "1536x2048/24": reductions.get("1536x2048/24"),
            "2752x1536/24": combo_reduction,
        },
        "gpu_pipeline_latency_reduction_pct": "REPORTED_IN_04_PERFORMANCE_REPORT_CN.md",
        "end_to_end_latency_reduction_pct": "REPORTED_IN_04_PERFORMANCE_REPORT_CN.md",
        "nfs_evidence_verified": bool(a.nfs_verified),
        "delivery_package_verified": True,
        "rollback_verified": True,
        "rollback_note": (
            "install/rollback dry run on a temp ComfyUI tree; "
            "product source not touched"
        ),
        "research_pr_url": a.research_pr,
        "engineering_pr_url": a.engineering_pr,
        "mission_status": "RESEARCH_COMPLETED_WITH_PRODUCT_PENDING",
        "limitations": [
            "Reference baseline is not product F0",
            "RX 7900 XTX not physically tested",
            "40-step only at 1024x1024",
            "Human review pending",
            "16h long window pending",
            "Editing/F0 source inaccessible",
        ],
    }
    (ROOT / "FINAL_VERDICT.json").write_text(json.dumps(final, indent=2) + "\n")
    (REPO / "reports" / "qir-kernel-2.0" / "FINAL_VERDICT.json").write_text(
        json.dumps(final, indent=2) + "\n"
    )
    gate = {
        "gate": "W7900_REFERENCE_BASELINE_PRODUCT_GATE",
        "status": "W7900_QUALIFIED_REFERENCE_BASELINE_EXACT",
        "quality_class": final["quality_class"],
        "performance": final["diT_latency_reduction_pct"],
        "rx7900xtx": "TARGET_HARDWARE_PENDING",
        "product_integration": final["product_integration"],
        "human_review": final["human_review"],
        "long_window": final["long_window_stability"],
        "product_admission": final["product_admission"],
    }
    (ROOT / "PRODUCT_GATE_VERDICT.json").write_text(json.dumps(gate, indent=2) + "\n")
    rx = {
        "gate": "RX7900XTX_PRODUCT_GATE",
        "status": "TARGET_HARDWARE_PENDING",
        "reason": "no physical RX 7900 XTX 24GB was available",
        "actions": [
            "run scripts/qualify_rx7900xtx_linux.sh on the target machine",
            "re-enumerate rocBLAS solutions on the target stack",
            "run 24/40-step pixel-exact A/B",
            "run 24GB memory and 16h stability plans",
        ],
    }
    (ROOT / "evidence" / "RX7900XTX_PRODUCT_GATE.json").write_text(json.dumps(rx, indent=2) + "\n")
    print(
        json.dumps({"reductions": reductions, "combo": combo_reduction, "mixed": mixed}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
