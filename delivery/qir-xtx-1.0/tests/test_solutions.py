"""R01.5 -- the registry key must cover the full GEMM signature."""

import hashlib

from helpers import make_signature, signature_row, write_solutions_csv

from qir_xtx import solutions


def _table(rows):
    return {"status": "LOADED", "entries": rows}


def test_full_signature_is_complete():
    signature = make_signature()
    assert signature.validate() == []
    assert len(signature.key()) == 64


def test_same_problem_size_different_device_changes_the_key():
    base = make_signature()
    other = make_signature(device="gfx1101:0")
    assert base.key() != other.key()


def test_same_problem_size_different_backend_changes_the_key():
    assert make_signature().key() != make_signature(backend="rocblas").key()


def test_same_problem_size_different_transpose_changes_the_key():
    assert make_signature().key() != make_signature(transpose_b="N").key()


def test_same_problem_size_different_leading_dimension_changes_the_key():
    assert make_signature().key() != make_signature(lda=8192).key()


def test_same_problem_size_different_library_identity_changes_the_key():
    assert make_signature().key() != make_signature(library_version="1.3.0").key()
    assert make_signature().key() != make_signature(library_sha256="d" * 64).key()


def test_incomplete_signature_falls_back_to_stock():
    result = solutions.lookup_solution(_table([]), make_signature(backend=None))
    assert result["status"] == "SIGNATURE_INCOMPLETE"
    assert result["fallback"] == "STOCK"
    assert {"field": "backend", "code": "SIGNATURE_FIELD_MISSING"} in result["errors"]


def test_unknown_signature_value_falls_back_to_stock():
    result = solutions.lookup_solution(_table([]), make_signature(layout="unknown"))
    assert result["status"] == "SIGNATURE_INCOMPLETE"
    assert result["errors"][0]["code"] == "SIGNATURE_VALUE_UNKNOWN"


def test_admitted_entry_matches_only_its_own_signature():
    signature = make_signature()
    table = _table([signature_row(signature)])
    match = solutions.lookup_solution(table, signature)
    assert match["status"] == "ADMITTED_EXACT"
    assert match["fallback"] is None
    miss = solutions.lookup_solution(table, make_signature(ldc=4096, lda=8192))
    assert miss["status"] == "NO_MATCH_STOCK_FALLBACK"
    assert miss["fallback"] == "STOCK"


def test_legacy_mnk_only_row_is_not_admitted():
    legacy_row = {"M": "4096", "N": "4096", "K": "4096", "dtype": "bf16",
                  "solution": "s1", "admission": "EXACT_ADMITTED",
                  "exact_sha256": "c" * 64, "dispatch_evidence": "x"}
    result = solutions.lookup_solution(_table([legacy_row]), make_signature())
    assert result["status"] == "NO_MATCH_STOCK_FALLBACK"
    summary = solutions.table_summary(_table([legacy_row]))
    assert summary["entries"] == 1
    assert summary["admitted_entries"] == 0
    assert summary["admissions"][0]["code"] == "ENTRY_SIGNATURE_INCOMPLETE"


def test_entry_with_wrong_signature_key_is_not_admitted():
    signature = make_signature()
    row = signature_row(signature, signature_key="f" * 64)
    admission = solutions.entry_admission(row)
    assert admission["admitted"] is False
    assert admission["code"] == "SIGNATURE_KEY_NOT_DERIVED"


def test_entry_without_exact_hash_or_dispatch_evidence_is_not_admitted():
    signature = make_signature()
    no_hash = signature_row(signature, exact_sha256="")
    assert solutions.entry_admission(no_hash)["code"] == "ENTRY_EXACT_HASH_MISSING"
    no_dispatch = signature_row(signature, dispatch_evidence="")
    assert solutions.entry_admission(no_dispatch)["code"] == "ENTRY_DISPATCH_EVIDENCE_MISSING"


def test_non_admitted_row_is_not_an_admission():
    signature = make_signature()
    row = signature_row(signature, admission="CANDIDATE")
    result = solutions.lookup_solution(_table([row]), signature)
    assert result["status"] == "ENTRY_NOT_ADMITTED"
    assert result["fallback"] == "STOCK"


def test_csv_roundtrip_preserves_the_key(tmp_path):
    signature = make_signature()
    path = write_solutions_csv(tmp_path / "solutions.csv", [signature_row(signature)])
    table = solutions.load_solution_table(path)
    assert table["status"] == "LOADED"
    summary = solutions.table_summary(table)
    assert summary["admitted_entries"] == 1
    assert summary["admissions"][0]["signature_key"] == signature.key()


def test_empty_csv_is_empty_and_absent_csv_is_absent(tmp_path):
    path = write_solutions_csv(tmp_path / "empty.csv", [])
    assert solutions.load_solution_table(path)["status"] == "EMPTY"
    assert solutions.load_solution_table(tmp_path / "missing.csv")["status"] == "ABSENT"


def test_table_columns_cover_every_signature_field():
    for name in solutions.SIGNATURE_FIELDS:
        assert name in solutions.TABLE_COLUMNS


def test_signature_key_is_a_canonical_hash_not_a_listing():
    signature = make_signature()
    payload = signature.canonical_json().encode("utf-8")
    assert signature.key() == hashlib.sha256(payload).hexdigest()
    assert '"M"' not in signature.canonical_json()
