"""Shared fixtures/helpers for the QIR-XTX test suite.

Everything here is synthetic test data.  The helpers never contact a GPU and
never mutate the shipped package.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from qir_xtx import identity as identity_module
from qir_xtx import solutions

ROOT = Path(__file__).resolve().parents[1]

GPU = {
    "available": True,
    "name": "AMD Radeon RX 7900 XTX",
    "arch": "gfx1100",
    "vram_bytes": 25_753_026_560,
    "vram_gib": 23.98,
    "torch": "2.12.0+rocm7.14.1",
    "hip": "7.14.60850",
}


def make_identity(**overrides) -> identity_module.SDKIdentity:
    """A complete, accepted SDK 10.2 identity (synthetic)."""
    base = {
        "rocm_sdk_version": "10.2.0",
        "hip_runtime_version": "7.14.60850",
        "torch_build": "2.12.0+rocm7.14.1",
        "rocblas_version": "5.5.0",
        "hipblaslt_version": "1.2.3",
        "miopen_version": "3.5.0",
        "loaded_library_hashes": {
            lib: hashlib.sha256(lib.encode("utf-8")).hexdigest()
            for lib in identity_module.REQUIRED_LIBRARIES
        },
        "platform_identity": {
            "os": "Linux",
            "machine": "x86_64",
            "python": "3.12.16",
            "rocm_path": "/opt/rocm",
            "gpu_arch": "gfx1100",
        },
        "sdk_version_source": "rocm_path_info_version",
        "library_evidence": {},
        "evidence": {},
    }
    base.update(overrides)
    return identity_module.SDKIdentity(**base)


def accepted_evaluation() -> dict:
    return identity_module.evaluate_identity(make_identity())


def make_signature(**overrides) -> solutions.GemmSignature:
    base = {
        "device": "gfx1100:0",
        "backend": "hipblaslt",
        "compute_type": "bf16",
        "accumulation_type": "fp32",
        "transpose_a": "N",
        "transpose_b": "T",
        "layout": "row",
        "lda": 4096,
        "ldb": 4096,
        "ldc": 4096,
        "stride_a": 0,
        "stride_b": 0,
        "stride_c": 0,
        "batch": 1,
        "bias": "NONE",
        "epilogue": "NONE",
        "workspace_bytes": 0,
        "library_name": "hipblaslt",
        "library_version": "1.2.3",
        "library_sha256": "b" * 64,
    }
    base.update(overrides)
    return solutions.GemmSignature(**base)


def signature_row(signature: solutions.GemmSignature | None = None, **overrides) -> dict:
    signature = signature or make_signature()
    row = signature.to_dict()
    row.update({
        "signature_key": signature.key(),
        "M": 4096,
        "N": 4096,
        "K": 4096,
        "dtype": "bf16",
        "solution_id": "synthetic-solution-1",
        "exact_sha256": "c" * 64,
        "median_ms": 1.0,
        "baseline_ms": 1.1,
        "speedup": 1.1,
        "dispatch_evidence": "observed dispatch id d-1",
        "admission": "EXACT_ADMITTED",
    })
    row.update(overrides)
    return {key: ("" if value is None else value) for key, value in row.items()}


def write_solutions_csv(path: Path, rows: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(solutions.TABLE_COLUMNS),
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_package(root: Path, files: dict[str, bytes | str],
                  evidence: dict[str, bytes | str] | None = None,
                  **manifest_overrides) -> Path:
    """Create a small package tree plus a valid v2 manifest; return the manifest path."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict] = {}

    def _write(relative: str, data: bytes | str) -> None:
        payload = data.encode("utf-8") if isinstance(data, str) else data
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        entries[relative] = {"sha256": sha256_bytes(payload), "bytes": len(payload)}

    for relative, data in files.items():
        _write(relative, data)
    evidence_entries: dict[str, dict] = {}
    for relative, data in (evidence or {}).items():
        full = f"evidence/{relative}"
        _write(full, data)
        evidence_entries[full] = entries[full]

    manifest = {
        "schema": "qir-xtx-artifact-manifest/2",
        "package": "qir-xtx-test",
        "generated_at": "2026-01-01T00:00:00+08:00",
        "product_admission": "PRODUCT_ADMISSION_NOT_ESTABLISHED",
        "file_count": len(entries),
        "files": entries,
        "evidence": {
            "root": "evidence",
            "entry_count": len(evidence_entries),
            "files": evidence_entries,
        },
    }
    manifest.update(manifest_overrides)
    path = root / "MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


def load_manifest(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_manifest(path: Path, data: dict) -> None:
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")


def fake_selftest_runner(index: int):
    """Deterministic 512x512 bf16 capture without touching a GPU."""
    from qir_xtx import numerics
    raw = b"\x00\x00" * (512 * 512)
    return numerics.capture(raw, (512, 512), "bf16", finite=True, source="synthetic-test")
