#!/usr/bin/env python3
"""Build the CLAIM_EVIDENCE_MATRIX.csv with real SHA256 values."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]


def sha(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default=None)
    a = ap.parse_args()
    hw = "W7900_GFX1100_48G"
    stack = "torch2.10.0+rocm7.2.4/rocblas5.2.0.dabb6df2b9"
    claims = [
        dict(
            claim_id="C1",
            claim_description="15-shape exact rocBLAS table is bitwise on real weights",
            baseline_run_id="QIR20-GEMM-SWEEP",
            candidate_run_id="QIR20-GEMM-SWEEP",
            source_code_path="delivery/qir-kernel-2.0/src/gemm_dispatch.py",
            raw_evidence_path="evidence/GEMM_SELECTION_W7900.jsonl",
            performance_verdict="EXACT_CANDIDATE",
            numerical_verdict="BITWISE",
            image_quality_verdict="N/A",
            product_verdict="W7900_QUALIFIED",
            limitations="random activations for full shapes; 256 real rows per shape",
        ),
        dict(
            claim_id="C2",
            claim_description="1024x1024 24-step DiT reduced 16.13%",
            baseline_run_id="QIR20-FINAL-1024-S24-BASE",
            candidate_run_id="QIR20-FINAL-1024-S24-EXACT",
            source_code_path="delivery/qir-kernel-2.0/configs/gemm_exact_w7900_linux.csv",
            raw_evidence_path="evidence/PERFORMANCE_SCOREBOARD.csv",
            performance_verdict="PASS_EXCELLENT",
            numerical_verdict="BITWISE",
            image_quality_verdict="PIXEL_EXACT",
            product_verdict="W7900_QUALIFIED",
            limitations="reference SDPA baseline",
        ),
        dict(
            claim_id="C3",
            claim_description="1024x1024 40-step DiT reduced 16.09%",
            baseline_run_id="QIR20-1024-S40-BASE",
            candidate_run_id="QIR20-1024-S40-EXACT",
            source_code_path="delivery/qir-kernel-2.0/configs/gemm_exact_w7900_linux.csv",
            raw_evidence_path="evidence/PERFORMANCE_SCOREBOARD.csv",
            performance_verdict="PASS_EXCELLENT",
            numerical_verdict="BITWISE",
            image_quality_verdict="PIXEL_EXACT",
            product_verdict="W7900_QUALIFIED",
            limitations="reference SDPA baseline",
        ),
        dict(
            claim_id="C4",
            claim_description="1536x1152 24-step DiT reduced 11.93%",
            baseline_run_id="QIR20-1536x1152-BASE",
            candidate_run_id="QIR20-1536x1152-EXACT",
            source_code_path="delivery/qir-kernel-2.0/configs/gemm_exact_w7900_linux.csv",
            raw_evidence_path="evidence/PERFORMANCE_SCOREBOARD.csv",
            performance_verdict="PASS_GOOD",
            numerical_verdict="BITWISE",
            image_quality_verdict="PIXEL_EXACT",
            product_verdict="W7900_QUALIFIED",
            limitations="reference SDPA baseline",
        ),
        dict(
            claim_id="C5",
            claim_description="1920x1088 24-step DiT reduced 10.15%",
            baseline_run_id="QIR20-1920x1088-BASE",
            candidate_run_id="QIR20-1920x1088-EXACT",
            source_code_path="delivery/qir-kernel-2.0/configs/gemm_exact_w7900_linux.csv",
            raw_evidence_path="evidence/PERFORMANCE_SCOREBOARD.csv",
            performance_verdict="PASS_GOOD",
            numerical_verdict="BITWISE",
            image_quality_verdict="PIXEL_EXACT",
            product_verdict="W7900_QUALIFIED",
            limitations="reference SDPA baseline",
        ),
        dict(
            claim_id="C6",
            claim_description="1536x2048 (12288 tok) 24-step DiT reduced 5.84%",
            baseline_run_id="QIR20-12288-BASE",
            candidate_run_id="QIR20-12288-EXACT",
            source_code_path="delivery/qir-kernel-2.0/configs/gemm_exact_w7900_linux.csv",
            raw_evidence_path="evidence/PERFORMANCE_SCOREBOARD.csv",
            performance_verdict="PASS",
            numerical_verdict="BITWISE",
            image_quality_verdict="PIXEL_EXACT",
            product_verdict="W7900_QUALIFIED",
            limitations="reference SDPA baseline",
        ),
        dict(
            claim_id="C7",
            claim_description="2752x1536 24-step exact GEMM reduced 6.09% (fresh repeat 5.71%)",
            baseline_run_id="QIR20-2752-BASE",
            candidate_run_id="QIR20-2752-EXACT",
            source_code_path="delivery/qir-kernel-2.0/configs/gemm_exact_w7900_linux.csv",
            raw_evidence_path="evidence/PERFORMANCE_SCOREBOARD.csv",
            performance_verdict="PASS",
            numerical_verdict="BITWISE",
            image_quality_verdict="PIXEL_EXACT",
            product_verdict="W7900_QUALIFIED",
            limitations="reference SDPA baseline; 24 steps only",
        ),
        dict(
            claim_id="C8",
            claim_description="Full DiT trajectory bitwise at 1024/24",
            baseline_run_id="QIR20-TRACE-BASE",
            candidate_run_id="QIR20-TRACE-EXACT",
            source_code_path="delivery/qir-kernel-2.0/benchmarks/compare_trajectory.py",
            raw_evidence_path="evidence/DIT_TRAJECTORY_BITWISE.json",
            performance_verdict="N/A",
            numerical_verdict="BITWISE_24_OF_24",
            image_quality_verdict="PIXEL_EXACT",
            product_verdict="W7900_QUALIFIED",
            limitations="one resolution/step count",
        ),
        dict(
            claim_id="C9",
            claim_description="Poster OCR CER 0.0 and identical pixels",
            baseline_run_id="QIR20-P3-BASE",
            candidate_run_id="QIR20-P3-EXACT",
            source_code_path="delivery/qir-kernel-2.0/evidence/QUALITY_SCOREBOARD.csv",
            raw_evidence_path="evidence/OCR_P3.json",
            performance_verdict="PASS",
            numerical_verdict="BITWISE",
            image_quality_verdict="OCR_EXACT",
            product_verdict="W7900_QUALIFIED",
            limitations="one prompt",
        ),
        dict(
            claim_id="C10",
            claim_description=(
                "Standalone 16512-token K/V layout cliff exists but "
                "in-model gain is not established"
            ),
            baseline_run_id="QIR20-LAYOUT-BASE",
            candidate_run_id="QIR20-LAYOUT-RESEARCH",
            source_code_path="delivery/qir-kernel-2.0/src/attention_layout.py",
            raw_evidence_path="evidence/LAYOUT_SCOREBOARD.csv",
            performance_verdict="NO_ESTABLISHED_GAIN_IN_MODEL",
            numerical_verdict="BITWISE",
            image_quality_verdict="PIXEL_EXACT",
            product_verdict="NOT_ADMITTED",
            limitations="fresh 2752 exact-only matches the layout combo within clock drift",
        ),
        dict(
            claim_id="C11",
            claim_description="30-request mixed queue passed with 0 failures",
            baseline_run_id="QIR20-SOAK-30",
            candidate_run_id="QIR20-SOAK-30",
            source_code_path="delivery/qir-kernel-2.0/benchmarks/mixed_queue_soak.py",
            raw_evidence_path="evidence/STABILITY_SUMMARY.json",
            performance_verdict="PASS_30_REQUESTS",
            numerical_verdict="N/A",
            image_quality_verdict="N/A",
            product_verdict="W7900_BOUNDED_SOAK",
            limitations="not the 16h long window",
        ),
        dict(
            claim_id="C12",
            claim_description="RX 7900 XTX target hardware qualification pending",
            baseline_run_id="QIR20-RX7900XTX",
            candidate_run_id="QIR20-RX7900XTX",
            source_code_path="delivery/qir-kernel-2.0/scripts/qualify_rx7900xtx_linux.sh",
            raw_evidence_path="evidence/RX7900XTX_PRODUCT_GATE.json",
            performance_verdict="NOT_RUN",
            numerical_verdict="NOT_RUN",
            image_quality_verdict="NOT_RUN",
            product_verdict="TARGET_HARDWARE_PENDING",
            limitations="no physical device",
        ),
    ]
    rows = []
    for c in claims:
        ev = ROOT / c["raw_evidence_path"]
        rows.append(
            {
                **c,
                "hardware_id": hw,
                "software_stack_id": stack,
                "repository_commit": a.commit,
                "artifact_sha256": sha(ev),
                "verdict": c["product_verdict"],
            }
        )
    p = REPO / "reports" / "qir-kernel-2.0" / "CLAIM_EVIDENCE_MATRIX.csv"
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {p} ({len(rows)} claims)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
