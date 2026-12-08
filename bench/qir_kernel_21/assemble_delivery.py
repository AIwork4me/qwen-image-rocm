"""Copy QIR-KERNEL-2.1 evidence into the delivery package and build manifests."""

from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DELIVERY = REPO / "delivery" / "qir-kernel-2.1"
RES = REPO / "bench" / "results" / "qir-kernel-2.1"
REPORTS = REPO / "reports" / "qir-kernel-2.1"
EVID = DELIVERY / "evidence"


def copy(src: Path, dst_name: str | None = None) -> None:
    if not src.exists():
        return
    target = EVID / (dst_name or src.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(src, target)
    else:
        shutil.copy2(src, target)


def main() -> int:
    EVID.mkdir(parents=True, exist_ok=True)
    copy(RES / "q24_composition" / "COMPOSITION_EXPERIMENT_MATRIX.csv")
    copy(RES / "q24_composition" / "COMPOSITION_PERFORMANCE_SCOREBOARD.csv")
    copy(RES / "q24_composition" / "COMPOSITION_NUMERICAL_SCOREBOARD.csv")
    copy(RES / "q24_composition" / "COMPOSITION_NUMERICAL_RESULTS.json")
    copy(RES / "q24_composition" / "Q24_GATE_VERDICT.json")
    copy(RES / "q23_vae" / "Q23_GATE_VERDICT.json")
    copy(RES / "q23_vae" / "VAE_FLOAT_OUTPUT_COMPARISON.jsonl")
    copy(RES / "q26_quality" / "FINAL_QUALITY_MATRIX.csv")
    copy(RES / "q26_quality" / "OCR_SCOREBOARD.csv")
    copy(RES / "q26_quality" / "FLOAT_OUTPUT_RESULTS.jsonl")
    copy(RES / "q26_quality" / "Q26_GATE_VERDICT.json")
    copy(RES / "q26_trajectory" / "TRAJECTORY_SUMMARY.json")
    copy(RES / "q27_memory" / "BF16_MEMORY_PARETO_FRONTIER.csv")
    copy(RES / "Q21_GATE_VERDICT.json")
    copy(RES / "Q22_GATE_VERDICT.json")
    copy(RES / "Q25_GATE_VERDICT.json")
    copy(RES / "Q27_GATE_VERDICT.json")
    copy(RES / "Q28_GATE_VERDICT.json")
    copy(RES / "Q29_GATE_VERDICT.json")
    copy(RES / "Q22_GUARD_OVERHEAD.json")
    copy(RES / "MUTATION_TEST_RESULTS.json")
    copy(RES / "q21_faults" / "TUNABLEOP_FAULT_INJECTION_RESULTS.json")
    copy(REPORTS / "CLAIM_EVIDENCE_MATRIX.csv")
    copy(REPORTS / "ENVIRONMENT_LOCK.json")
    copy(REPORTS / "BASELINE_IDENTITY.json")
    copy(REPORTS / "SOURCE_RUNTIME_IDENTITY.json")
    copy(REPORTS / "TUNABLEOP_SOURCE_RCA.md")
    copy(REPORTS / "RUNTIME_GUARD_REPORT.md")
    copy(REPORTS / "COMPOSITION_PERFORMANCE_REPORT.md")
    copy(REPORTS / "COMPOSITION_QUALITY_REPORT.md")
    copy(REPORTS / "COMPOSITION_INTERACTION_ANALYSIS.md")
    copy(REPORTS / "STABILITY_REPORT.md")
    copy(REPORTS / "HIGH_RES_40STEP_REPORT.md")
    copy(REPORTS / "FINAL_REPORT_ZH.md")
    copy(REPORTS / "EXECUTIVE_SUMMARY_EN.md")
    copy(REPORTS / "TECHNOLOGY_TRANSFER_REPORT_CN.md")
    copy(REPORTS / "OPEN_RESEARCH_BACKLOG.md")
    copy(REPORTS / "FINAL_VERDICT.json")
    copy(Path("/work/qir21/operator/operator_verify.json"), "OPERATOR_VERIFY.json")
    copy(Path("/work/qir21/stability/STABILITY_SUMMARY.json"))
    copy(Path("/work/qir21/stability/MIXED_QUEUE_RAW_RESULTS.jsonl"))
    copy(Path("/work/qir21/install_rollback/INSTALLATION_TEST_RESULTS.json"))
    copy(Path("/work/qir21/install_rollback/ROLLBACK_TEST_RESULTS.json"))
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, str(DELIVERY / "scripts/build_manifest.py")],
        check=True,
        cwd=str(DELIVERY),
    )
    print("DELIVERY_EVIDENCE_READY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
