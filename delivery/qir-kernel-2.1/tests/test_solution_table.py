import json
from pathlib import Path

from src.solution_table import parse_table

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "configs" / "gemm_exact_w7900_linux.csv"
PROFILE = json.loads((ROOT / "configs" / "w7900_linux_qir21.json").read_text())


def test_shipped_table_parses_strictly():
    t = parse_table(
        CSV,
        expected_sha256=PROFILE["csv_sha256"],
        expected_validators=PROFILE["csv_validators"],
        expected_entries=15,
    )
    assert t.ok, t.errors
    assert len(t.rows) == 15
    assert all(r.solution.startswith("Gemm_Rocblas_") for r in t.rows)
    assert t.rows[0].lda == t.rows[0].k


def _write(tmp_path, text):
    p = tmp_path / "t.csv"
    p.write_text(text)
    return p


def test_truncated_table_rejected(tmp_path):
    text = CSV.read_text()
    p = _write(tmp_path, text[: len(text) // 2])
    t = parse_table(p)
    assert not t.ok


def test_duplicate_key_rejected(tmp_path):
    lines = CSV.read_text().splitlines()
    lines.append(lines[5])
    p = _write(tmp_path, "\n".join(lines) + "\n")
    t = parse_table(p)
    assert any("duplicate" in e for e in t.errors)


def test_wrong_leading_dimension_rejected(tmp_path):
    text = CSV.read_text()
    text = text.replace("tn_4096_4096_4096_ld_4096_4096_4096", "tn_4096_4096_4096_ld_1_4096_4096")
    p = _write(tmp_path, text)
    t = parse_table(p)
    assert any("leading dimensions" in e for e in t.errors)


def test_sha_mismatch_rejected(tmp_path):
    t = parse_table(CSV, expected_sha256="0" * 64)
    assert any("sha256" in e for e in t.errors)


def test_missing_validator_rejected(tmp_path):
    text = "\n".join(CSV.read_text().splitlines()[1:]) + "\n"
    p = _write(tmp_path, text)
    t = parse_table(p)
    assert any("missing validators" in e for e in t.errors)


def test_unknown_op_rejected(tmp_path):
    text = CSV.read_text().replace("GemmTunableOp_BFloat16_TN", "GemmAndBiasTunableOp_BFloat16_TN")
    p = _write(tmp_path, text)
    t = parse_table(p)
    assert any("unexpected op" in e for e in t.errors)
