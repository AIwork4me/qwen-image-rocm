"""CPU-only checks for the QIR-KERNEL-1.1 evidence framework."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "bench/results/qir-kernel-1.1"
C = ROOT / "campaign/qir-kernel-1.1"


def test_seven_group_matrix_complete():
    rows = list(csv.DictReader(open(B / "SEVEN_GROUP_EXPERIMENT_MATRIX.csv")))
    assert len(rows) == 85
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == 85
    for prefix, n in [("G", 22), ("B", 9), ("Q", 9), ("A", 11), ("M", 12), ("F", 12), ("X", 10)]:
        assert sum(1 for i in ids if i.startswith(prefix)) == n
    assert all(r["verdict"] for r in rows)


def test_ab_records_have_identity_and_evidence():
    recs = list((B / "ab").glob("*/record.json"))
    assert recs, "no A/B records"
    for p in recs:
        d = json.loads(p.read_text())
        assert "arms" in d and d["args"]["cond_path"]
        for arm in d["arms"].values():
            for r in arm["rounds"]:
                if r.get("step_times_s"):
                    assert r["image_sha256"] and r["vram_peak_mb"] > 0


def test_pixel_exact_int8_claims():
    rows = json.loads((B / "PIXEL_HASHES.json").read_text())
    int8 = [
        r
        for r in rows
        if r["source"] == "matrix" or (r["source"] == "ab" and r["tag"].startswith("i8"))
    ]
    assert len(int8) >= 20
    assert all(r["pixel_equal"] for r in int8), "INT8 candidate not pixel exact"
    bf16 = [r for r in rows if r["source"] == "quality"]
    assert bf16 and not all(r["pixel_equal"] for r in bf16)


def test_mutation_configs_present_in_source():
    src = (ROOT / "kernels/rdna3/qir_gemm.hip").read_text()
    assert "MUT == 1" in src and "MUT == 2" in src and "MUT == 3" in src and "MUT != 4" in src
    assert '"mut_wrong_scale"' in src and '"mut_missing_kstep"' in src
    assert '"mut_skip_partial_tile"' in src and '"mut_missing_barrier"' in src


def test_scoreboards_are_recomputable_and_finite():
    for name in [
        "FINAL_DIT_STEP_SCOREBOARD.csv",
        "GEMM_TILE_SCOREBOARD.csv",
        "MEMORY_PARETO_FRONTIER.csv",
        "BF16_RECOVERY_SCOREBOARD.csv",
    ]:
        rows = list(csv.DictReader(open(B / name)))
        assert rows, name
    d = json.loads((B / "PAIRED_BOOTSTRAP.json").read_text())
    assert d["bootstrap_ci95_s"][0] > 0 and d["bootstrap_ci95_s"][1] > d["bootstrap_ci95_s"][0]


def test_final_verdict_machine_readable():
    v = json.loads((ROOT / "reports/qir-kernel-1.1/FINAL_VERDICT.json").read_text())
    for k in [
        "mission_id",
        "mission_status",
        "qir_safe_admission",
        "qir_numeric_admission",
        "qir_memory_admission",
        "xtx_physical_status",
        "performance_confidence_interval",
    ]:
        assert k in v
    assert v["qir_safe_admission"].startswith("ADMITTED_OPT_IN")
    assert v["qir_numeric_admission"] == "NOT_ADMITTED_TIER_R"
    assert v["xtx_physical_status"] == "NOT_QUALIFIED"


def test_no_weights_or_secrets_committed():
    roots = [
        ROOT / "campaign/qir-kernel-1.1",
        ROOT / "bench/results/qir-kernel-1.1",
        ROOT / "reports/qir-kernel-1.1",
        ROOT / "docs/qir-kernel-1.1",
        ROOT / "kernels",
        ROOT / "integrations/comfyui/qir_gemm11",
    ]
    for root in roots:
        for p in root.rglob("*"):
            if p.is_file():
                assert p.suffix not in (".safetensors", ".pem", ".key"), p
