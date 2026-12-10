"""R01.4 -- manifest verification fails closed on every escape class."""

import json
import os
import subprocess

import pytest

from helpers import load_manifest, save_manifest, write_package

from qir_xtx import manifest


def _code(exc_info) -> str:
    return exc_info.value.code


def test_valid_package_verifies(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello", "src/b.py": "print(1)"},
                         evidence={"run.txt": "evidence"})
    result = manifest.verify_manifest(path, scan_extra=True)
    assert result["status"] == "MANIFEST_VERIFIED"
    assert result["verified_files"] == 3
    assert result["declared_file_count"] == 3
    assert result["evidence_files"] == 1


def test_empty_manifest_is_rejected(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello"}, evidence={"run.txt": "e"})
    data = load_manifest(path)
    data["files"] = {}
    data["file_count"] = 0
    data["evidence"]["files"] = {}
    data["evidence"]["entry_count"] = 0
    save_manifest(path, data)
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_EMPTY"


def test_missing_hash_is_rejected(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello"}, evidence={"run.txt": "e"})
    data = load_manifest(path)
    del data["files"]["a.txt"]["sha256"]
    save_manifest(path, data)
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_HASH_MISSING"


def test_invalid_hash_is_rejected(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello"}, evidence={"run.txt": "e"})
    data = load_manifest(path)
    data["files"]["a.txt"]["sha256"] = "xyz"
    save_manifest(path, data)
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_HASH_INVALID"


def test_absolute_path_is_rejected(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    path = write_package(tmp_path / "pkg", {"a.txt": "hello"}, evidence={"run.txt": "e"})
    data = load_manifest(path)
    data["files"][str(outside)] = {"sha256": "0" * 64, "bytes": 6}
    data["file_count"] = len(data["files"])
    save_manifest(path, data)
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_PATH_TRAVERSAL"


def test_parent_traversal_is_rejected(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello"}, evidence={"run.txt": "e"})
    data = load_manifest(path)
    data["files"]["../escape.txt"] = {"sha256": "0" * 64, "bytes": 1}
    data["file_count"] = len(data["files"])
    save_manifest(path, data)
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_PATH_TRAVERSAL"


def _make_junction(link, target) -> bool:
    if os.name != "nt":
        try:
            os.symlink(target, link, target_is_directory=True)
            return True
        except OSError:
            return False
    completed = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True, text=True,
    )
    return completed.returncode == 0 and os.path.exists(link)


def test_symlink_or_junction_escape_is_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside-the-package", encoding="utf-8")
    package = tmp_path / "pkg"
    path = write_package(package, {"a.txt": "hello"}, evidence={"run.txt": "e"})
    link = package / "link"
    if not _make_junction(link, outside):
        pytest.skip("symlink/junction creation is not available in this environment")
    data = load_manifest(path)
    data["files"]["link/secret.txt"] = {"sha256": "0" * 64, "bytes": 1}
    data["file_count"] = len(data["files"])
    save_manifest(path, data)
    try:
        with pytest.raises(manifest.ManifestError) as error:
            manifest.verify_manifest(path)
        assert _code(error) == "MANIFEST_SYMLINK_ESCAPE"
    finally:
        try:
            os.rmdir(link)  # removes the reparse point, never the target contents
        except OSError:
            pass


def test_declared_file_count_mismatch_is_rejected(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello", "b.txt": "world"},
                         evidence={"run.txt": "e"})
    data = load_manifest(path)
    data["file_count"] = 7
    save_manifest(path, data)
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_FILE_COUNT_MISMATCH"


def test_expected_file_count_mismatch_is_rejected(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello"}, evidence={"run.txt": "e"})
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path, expected_file_count=42)
    assert _code(error) == "MANIFEST_FILE_COUNT_MISMATCH"


def test_evidence_tampering_is_rejected(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello"}, evidence={"run.txt": "original"})
    data = load_manifest(path)
    data["evidence"]["files"]["evidence/run.txt"]["sha256"] = "0" * 64
    save_manifest(path, data)
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_EVIDENCE_MISMATCH"


def test_missing_evidence_file_is_rejected(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello"}, evidence={"run.txt": "e"})
    data = load_manifest(path)
    del data["files"]["evidence/run.txt"]
    data["file_count"] = len(data["files"])
    save_manifest(path, data)
    (tmp_path / "pkg" / "evidence" / "run.txt").unlink()
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_EVIDENCE_MISMATCH"


def test_missing_evidence_section_is_rejected(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello"}, evidence={"run.txt": "e"})
    data = load_manifest(path)
    del data["evidence"]
    save_manifest(path, data)
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_EVIDENCE_MISSING"


def test_unlisted_file_is_rejected_only_with_scan(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello"}, evidence={"run.txt": "e"})
    (tmp_path / "pkg" / "dropped.bin").write_bytes(b"unlisted")
    manifest.verify_manifest(path)  # without scan the extra file is out of scope
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path, scan_extra=True)
    assert _code(error) == "MANIFEST_UNLISTED_FILE"


def test_missing_listed_file_is_rejected(tmp_path):
    path = write_package(tmp_path / "pkg", {"a.txt": "hello", "b.txt": "world"},
                         evidence={"run.txt": "e"})
    (tmp_path / "pkg" / "b.txt").unlink()
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_FILE_MISSING"


def test_duplicate_manifest_key_is_rejected(tmp_path):
    package = tmp_path / "pkg"
    write_package(package, {"a.txt": "hello"}, evidence={"run.txt": "e"})
    duplicated = (
        '{"schema": "qir-xtx-artifact-manifest/2", "file_count": 1, '
        '"files": {"a.txt": {"sha256": "' + "0" * 64 + '"}, '
        '"a.txt": {"sha256": "' + "1" * 64 + '"}}, '
        '"evidence": {"entry_count": 0, "files": {}}}'
    )
    path = package / "DUP.json"
    path.write_text(duplicated, encoding="utf-8")
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_DUPLICATE_PATH"


def test_unreadable_manifest_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(manifest.ManifestError) as error:
        manifest.verify_manifest(path)
    assert _code(error) == "MANIFEST_UNREADABLE"


def test_absolute_path_resolution_helper_rejects_drive_letters(tmp_path):
    with pytest.raises(manifest.ManifestError) as error:
        manifest.resolve_member(tmp_path, "C:/windows/system32/drivers/etc/hosts")
    assert _code(error) == "MANIFEST_PATH_TRAVERSAL"


def test_build_manifest_records_evidence_and_counts(tmp_path):
    package = tmp_path / "pkg"
    write_package(package, {"a.txt": "hello"})
    (package / "MANIFEST.json").unlink()
    (package / "evidence").mkdir(exist_ok=True)
    (package / "evidence" / "run.txt").write_text("evidence", encoding="utf-8")
    built = manifest.build_manifest(package, generated_at="2026-01-01T00:00:00+08:00")
    assert built["schema"] == manifest.SCHEMA
    assert built["file_count"] == 2  # a.txt + evidence/run.txt
    assert built["evidence"]["entry_count"] == 1
    (package / "ARTIFACT_MANIFEST.json").write_text(json.dumps(built), encoding="utf-8")
    result = manifest.verify_manifest(package / "ARTIFACT_MANIFEST.json", scan_extra=True)
    assert result["status"] == "MANIFEST_VERIFIED"
