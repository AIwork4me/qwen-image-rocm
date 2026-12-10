"""Fail-closed artifact manifest verification (R01.4).

Every rejection below is a *hard* failure: the verifier never downgrades an
unreadable, incomplete, escaping or drifting manifest to a warning.

Threat model for the scaffold
-----------------------------
* empty manifest (nothing listed, so "0 mismatches" would look like success)
* entry without a hash
* absolute path or ``..`` traversal in an entry
* symlink / Windows reparse point (junction) escape
* declared file count that does not match the listed entries
* evidence files that do not match their recorded hashes
* duplicate entry names (JSON keeps only the last one)
* unlisted files in the package tree (optional scan)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path, PurePosixPath

from .errors import GuardError

SCHEMA = "qir-xtx-artifact-manifest/2"
LAYER = "package_integrity"
DEFAULT_IGNORE_PARTS = {"__pycache__", ".pytest_cache", ".git"}
DEFAULT_IGNORE_SUFFIXES = {".pyc", ".pyo", ".tmp"}

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_DRIVE = re.compile(r"^[A-Za-z]:")


class ManifestError(GuardError):
    def __init__(self, code: str, message: str, detail: dict | None = None):
        super().__init__(LAYER, code, message, detail)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_reparse_point(path: Path) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    attributes = getattr(info, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(reparse_flag and attributes & reparse_flag)


def _within(root: Path, target: Path) -> bool:
    try:
        root_n = os.path.normcase(str(root.resolve()))
        target_n = os.path.normcase(str(target.resolve()))
        return os.path.commonpath([root_n, target_n]) == root_n
    except (OSError, ValueError):
        return False


def resolve_member(root: Path, relative: str) -> Path:
    """Resolve a manifest member path, rejecting every escape form.

    Raises :class:`ManifestError` with ``MANIFEST_PATH_TRAVERSAL`` or
    ``MANIFEST_SYMLINK_ESCAPE``.
    """
    text = str(relative).replace("\\", "/").strip()
    if not text:
        raise ManifestError("MANIFEST_PATH_TRAVERSAL", "empty manifest member path",
                            {"path": relative})
    if text.startswith("/") or text.startswith("//") or _DRIVE.match(text):
        raise ManifestError("MANIFEST_PATH_TRAVERSAL", "absolute manifest member path",
                            {"path": relative})
    parts = PurePosixPath(text).parts
    if not parts or any(part in ("..", ".") for part in parts):
        raise ManifestError("MANIFEST_PATH_TRAVERSAL", "dot or parent traversal in manifest path",
                            {"path": relative})
    current = Path(root)
    for part in parts:
        current = current / part
        if _is_reparse_point(current):
            raise ManifestError(
                "MANIFEST_SYMLINK_ESCAPE",
                "manifest member is or passes through a symlink/reparse point",
                {"path": relative, "component": str(current)},
            )
    if not _within(Path(root), current):
        raise ManifestError("MANIFEST_PATH_TRAVERSAL", "manifest member resolves outside the package root",
                            {"path": relative})
    return current


def load_manifest(path: Path) -> tuple[dict, list[str]]:
    path = Path(path)
    if not path.is_file():
        raise ManifestError("MANIFEST_MISSING", "manifest file does not exist", {"path": str(path)})
    duplicates: list[str] = []

    def hook(pairs):
        seen = set()
        result = {}
        for key, value in pairs:
            if key in seen:
                duplicates.append(key)
            seen.add(key)
            result[key] = value
        return result

    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw, object_pairs_hook=hook)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError("MANIFEST_UNREADABLE", "manifest cannot be read as JSON",
                            {"path": str(path), "error": str(exc)}) from exc
    if not isinstance(data, dict):
        raise ManifestError("MANIFEST_SCHEMA_INVALID", "manifest root must be an object",
                            {"path": str(path)})
    if not isinstance(data.get("files"), dict):
        raise ManifestError("MANIFEST_SCHEMA_INVALID", "manifest must contain a files object",
                            {"path": str(path)})
    return data, duplicates


def verify_manifest(
    manifest_path: Path,
    root: Path | None = None,
    expected_file_count: int | None = None,
    expected_evidence_count: int | None = None,
    scan_extra: bool = False,
    ignore_parts: set[str] | None = None,
    ignore_suffixes: set[str] | None = None,
) -> dict:
    """Verify a manifest and return a ``MANIFEST_VERIFIED`` summary.

    Raises :class:`ManifestError` for any violation; the error detail contains
    every violation found, not just the first.
    """
    manifest_path = Path(manifest_path)
    root = Path(root) if root is not None else manifest_path.parent
    data, duplicates = load_manifest(manifest_path)
    files = data["files"]
    violations: list[dict] = []

    def violation(code: str, message: str, detail: dict | None = None):
        violations.append({"code": code, "message": message, "detail": detail or {}})

    if duplicates:
        violation("MANIFEST_DUPLICATE_PATH", "duplicate keys in manifest JSON",
                  {"keys": sorted(set(duplicates))})

    if data.get("schema") != SCHEMA:
        violation("MANIFEST_SCHEMA_INVALID", "unsupported manifest schema",
                  {"schema": data.get("schema"), "expected": SCHEMA})

    if not files:
        violation("MANIFEST_EMPTY", "manifest lists no files; an empty manifest cannot verify anything")

    verified = 0
    for relative, meta in files.items():
        try:
            target = resolve_member(root, relative)
        except ManifestError as exc:
            violation(exc.code, exc.message, exc.detail)
            continue
        if not isinstance(meta, dict):
            violation("MANIFEST_SCHEMA_INVALID", "file entry must be an object", {"path": relative})
            continue
        expected_hash = meta.get("sha256")
        if not expected_hash:
            violation("MANIFEST_HASH_MISSING", "file entry has no sha256", {"path": relative})
        elif not _HEX64.match(str(expected_hash)):
            violation("MANIFEST_HASH_INVALID", "sha256 is not 64 lowercase hex characters",
                      {"path": relative, "sha256": expected_hash})
        if not target.is_file():
            violation("MANIFEST_FILE_MISSING", "listed file does not exist", {"path": relative})
            continue
        if expected_hash and _HEX64.match(str(expected_hash)):
            actual = _sha256_file(target)
            if actual != expected_hash:
                violation("MANIFEST_HASH_MISMATCH", "sha256 does not match the manifest",
                          {"path": relative, "expected": expected_hash, "actual": actual})
                continue
        declared_bytes = meta.get("bytes")
        if declared_bytes is not None:
            actual_bytes = target.stat().st_size
            if int(declared_bytes) != actual_bytes:
                violation("MANIFEST_BYTE_SIZE_MISMATCH", "byte size does not match the manifest",
                          {"path": relative, "expected": declared_bytes, "actual": actual_bytes})
                continue
        verified += 1

    declared_count = data.get("file_count")
    if declared_count is None:
        violation("MANIFEST_FILE_COUNT_MISSING", "manifest does not declare file_count",
                  {"entries": len(files)})
    elif int(declared_count) != len(files):
        violation("MANIFEST_FILE_COUNT_MISMATCH", "declared file_count differs from the listed entries",
                  {"declared": declared_count, "entries": len(files)})
    if expected_file_count is not None and int(expected_file_count) != len(files):
        violation("MANIFEST_FILE_COUNT_MISMATCH", "expected file count differs from the manifest",
                  {"expected": expected_file_count, "entries": len(files)})

    evidence = data.get("evidence")
    evidence_count = 0
    if not isinstance(evidence, dict) or not isinstance(evidence.get("files"), dict):
        violation("MANIFEST_EVIDENCE_MISSING", "manifest has no evidence section",
                  {"expected_schema_key": "evidence.files"})
    else:
        evidence_files = evidence["files"]
        evidence_count = len(evidence_files)
        if not evidence_files:
            violation("MANIFEST_EVIDENCE_MISMATCH", "evidence section is empty", {})
        declared_evidence = evidence.get("entry_count")
        if declared_evidence is None:
            violation("MANIFEST_EVIDENCE_MISMATCH", "evidence section does not declare entry_count", {})
        elif int(declared_evidence) != evidence_count:
            violation("MANIFEST_EVIDENCE_MISMATCH", "evidence entry_count differs from listed files",
                      {"declared": declared_evidence, "entries": evidence_count})
        if expected_evidence_count is not None and int(expected_evidence_count) != evidence_count:
            violation("MANIFEST_EVIDENCE_MISMATCH", "expected evidence count differs",
                      {"expected": expected_evidence_count, "entries": evidence_count})
        for relative, meta in evidence_files.items():
            try:
                target = resolve_member(root, relative)
            except ManifestError as exc:
                violation(exc.code, exc.message, exc.detail)
                continue
            if not isinstance(meta, dict) or not meta.get("sha256"):
                violation("MANIFEST_EVIDENCE_MISMATCH", "evidence entry has no sha256",
                          {"path": relative})
                continue
            if not target.is_file():
                violation("MANIFEST_EVIDENCE_MISMATCH", "evidence file is missing", {"path": relative})
                continue
            actual = _sha256_file(target)
            if actual != meta["sha256"]:
                violation("MANIFEST_EVIDENCE_MISMATCH", "evidence hash does not match the manifest",
                          {"path": relative, "expected": meta["sha256"], "actual": actual})

    if scan_extra:
        ignored_parts = DEFAULT_IGNORE_PARTS | set(ignore_parts or ())
        ignored_suffixes = DEFAULT_IGNORE_SUFFIXES | set(ignore_suffixes or ())
        listed = {PurePosixPath(str(p).replace("\\", "/")) for p in files}
        for candidate in sorted(Path(root).rglob("*")):
            if not candidate.is_file():
                continue
            if candidate.resolve() == manifest_path.resolve():
                continue
            if any(part in ignored_parts for part in candidate.relative_to(root).parts):
                continue
            if candidate.suffix in ignored_suffixes:
                continue
            relative = PurePosixPath(candidate.relative_to(root).as_posix())
            if relative not in listed:
                violation("MANIFEST_UNLISTED_FILE", "file exists in the package but is not in the manifest",
                          {"path": str(relative)})

    if violations:
        first = violations[0]
        raise ManifestError(
            first["code"],
            f"manifest verification failed with {len(violations)} violation(s)",
            {"violations": violations, "manifest": str(manifest_path)},
        )

    return {
        "schema": "qir-xtx-manifest-verification/1",
        "status": "MANIFEST_VERIFIED",
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "verified_files": verified,
        "declared_file_count": len(files),
        "evidence_files": evidence_count,
        "scanned_extra_files": bool(scan_extra),
    }


def _iter_package_files(root: Path, ignore_parts: set[str], ignore_suffixes: set[str],
                        skip: Path | None = None) -> list[PurePosixPath]:
    result: list[PurePosixPath] = []
    for candidate in sorted(Path(root).rglob("*")):
        if not candidate.is_file():
            continue
        if skip is not None and candidate.resolve() == skip.resolve():
            continue
        parts = candidate.relative_to(root).parts
        if any(part in ignore_parts for part in parts):
            continue
        if candidate.suffix in ignore_suffixes:
            continue
        result.append(PurePosixPath(candidate.relative_to(root).as_posix()))
    return result


def build_manifest(root: Path, evidence_root: str = "evidence", generated_at: str | None = None,
                   package: str = "qir-xtx-1.0",
                   product_admission: str = "PRODUCT_ADMISSION_NOT_ESTABLISHED") -> dict:
    """Build a complete manifest for ``root`` (the package directory)."""
    root = Path(root)
    ignore_parts = set(DEFAULT_IGNORE_PARTS)
    ignore_suffixes = set(DEFAULT_IGNORE_SUFFIXES)
    skip = root / "ARTIFACT_MANIFEST.json"
    entries: dict[str, dict] = {}
    for relative in _iter_package_files(root, ignore_parts, ignore_suffixes, skip=skip):
        target = root / relative
        entries[relative.as_posix()] = {
            "sha256": _sha256_file(target),
            "bytes": target.stat().st_size,
        }
    evidence_dir = root / evidence_root
    evidence_entries: dict[str, dict] = {}
    if evidence_dir.is_dir():
        for candidate in sorted(evidence_dir.rglob("*")):
            if not candidate.is_file():
                continue
            if candidate.suffix in ignore_suffixes or "__pycache__" in candidate.parts:
                continue
            relative = PurePosixPath(candidate.relative_to(root).as_posix())
            evidence_entries[relative.as_posix()] = {
                "sha256": _sha256_file(candidate),
                "bytes": candidate.stat().st_size,
            }
    return {
        "schema": SCHEMA,
        "package": package,
        "generated_at": generated_at or "",
        "product_admission": product_admission,
        "hash_algorithm": "sha256",
        "file_count": len(entries),
        "files": dict(sorted(entries.items())),
        "evidence": {
            "root": evidence_root,
            "entry_count": len(evidence_entries),
            "files": dict(sorted(evidence_entries.items())),
        },
    }
