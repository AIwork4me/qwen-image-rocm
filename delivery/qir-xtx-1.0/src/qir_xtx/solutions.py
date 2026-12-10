"""GEMM solution registry keyed by the full operator signature (R01.5).

The historical key was ``(M, N, K, dtype)``.  Two kernels with the same problem
size can differ in device, backend, compute/accumulation type, transposes,
layout, leading dimensions, batch, bias, epilogue, workspace and library
identity; a match on M/N/K/dtype therefore admits an algorithm that was never
measured for the actual call.

Here the registry key is the sha256 of the complete, validated signature.  An
incomplete or unknown signature returns a stock fallback, never a match.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .errors import GuardError

SCHEMA = "qir-xtx-gemm-signature/1"
LAYER = "solution_registry"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")

SUPPORTED_COMPUTE_TYPES = {"bf16", "fp16", "fp32", "fp64", "int8"}
SUPPORTED_ACCUM_TYPES = {"bf16", "fp16", "fp32", "fp64", "int32"}
SUPPORTED_TRANSPOSE = {"N", "T"}
SUPPORTED_LAYOUTS = {"row", "col"}
SUPPORTED_BIAS = {"NONE", "BIAS"}
SUPPORTED_EPILOGUES = {"NONE", "RELU", "GELU", "BIAS_RELU", "BIAS_GELU"}

SIGNATURE_FIELDS = (
    "device",
    "backend",
    "compute_type",
    "accumulation_type",
    "transpose_a",
    "transpose_b",
    "layout",
    "lda",
    "ldb",
    "ldc",
    "stride_a",
    "stride_b",
    "stride_c",
    "batch",
    "bias",
    "epilogue",
    "workspace_bytes",
    "library_name",
    "library_version",
    "library_sha256",
)

INT_FIELDS = ("lda", "ldb", "ldc", "stride_a", "stride_b", "stride_c",
              "batch", "workspace_bytes")

TABLE_COLUMNS = ("signature_key",) + SIGNATURE_FIELDS + (
    "M", "N", "K", "dtype", "solution_id", "exact_sha256",
    "median_ms", "baseline_ms", "speedup", "dispatch_evidence", "admission",
)


@dataclass(frozen=True)
class GemmSignature:
    device: str | None = None
    backend: str | None = None
    compute_type: str | None = None
    accumulation_type: str | None = None
    transpose_a: str | None = None
    transpose_b: str | None = None
    layout: str | None = None
    lda: int | None = None
    ldb: int | None = None
    ldc: int | None = None
    stride_a: int | None = None
    stride_b: int | None = None
    stride_c: int | None = None
    batch: int | None = None
    bias: str | None = None
    epilogue: str | None = None
    workspace_bytes: int | None = None
    library_name: str | None = None
    library_version: str | None = None
    library_sha256: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def key(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def validate(self) -> list[dict]:
        """Return every signature defect; an empty list means complete."""
        problems: list[dict] = []

        def missing(name: str):
            value = getattr(self, name)
            if value is None or (isinstance(value, str) and not value.strip()):
                problems.append({"field": name, "code": "SIGNATURE_FIELD_MISSING"})
                return True
            return False

        for name in SIGNATURE_FIELDS:
            if missing(name):
                continue
            value = getattr(self, name)
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered in ("unknown", "any", "auto", "*", "n/a"):
                    problems.append({"field": name, "code": "SIGNATURE_VALUE_UNKNOWN",
                                     "value": value})
                    continue
            if name == "transpose_a" or name == "transpose_b":
                if value not in SUPPORTED_TRANSPOSE:
                    problems.append({"field": name, "code": "SIGNATURE_VALUE_UNKNOWN",
                                     "value": value})
            elif name == "layout":
                if value not in SUPPORTED_LAYOUTS:
                    problems.append({"field": name, "code": "SIGNATURE_VALUE_UNKNOWN",
                                     "value": value})
            elif name == "compute_type":
                if value not in SUPPORTED_COMPUTE_TYPES:
                    problems.append({"field": name, "code": "SIGNATURE_VALUE_UNKNOWN",
                                     "value": value})
            elif name == "accumulation_type":
                if value not in SUPPORTED_ACCUM_TYPES:
                    problems.append({"field": name, "code": "SIGNATURE_VALUE_UNKNOWN",
                                     "value": value})
            elif name == "bias":
                if value not in SUPPORTED_BIAS:
                    problems.append({"field": name, "code": "SIGNATURE_VALUE_UNKNOWN",
                                     "value": value})
            elif name == "epilogue":
                if value not in SUPPORTED_EPILOGUES:
                    problems.append({"field": name, "code": "SIGNATURE_VALUE_UNKNOWN",
                                     "value": value})
            elif name in INT_FIELDS:
                if not isinstance(value, int) or isinstance(value, bool):
                    problems.append({"field": name, "code": "SIGNATURE_SHAPE_INVALID",
                                     "value": value})
                elif name == "workspace_bytes" and value < 0:
                    problems.append({"field": name, "code": "SIGNATURE_SHAPE_INVALID",
                                     "value": value})
                elif name in ("lda", "ldb", "ldc", "batch") and value < 1:
                    problems.append({"field": name, "code": "SIGNATURE_SHAPE_INVALID",
                                     "value": value})
                elif name.startswith("stride_") and value < 0:
                    problems.append({"field": name, "code": "SIGNATURE_SHAPE_INVALID",
                                     "value": value})
            elif name == "library_sha256":
                if not _HEX64.match(str(value)):
                    problems.append({"field": name, "code": "SIGNATURE_LIBRARY_UNKNOWN",
                                     "value": value})
        return problems


def signature_from_entry(entry: dict) -> GemmSignature | None:
    """Rebuild a signature from a registry row; None when it cannot be rebuilt."""
    values: dict = {}
    for name in SIGNATURE_FIELDS:
        raw = entry.get(name)
        if raw is None:
            return None
        if isinstance(raw, str):
            raw = raw.strip()
            if not raw:
                return None
        if name in INT_FIELDS:
            try:
                values[name] = int(raw)
            except (TypeError, ValueError):
                return None
        else:
            values[name] = raw
    return GemmSignature(**values)


def entry_admission(entry: dict) -> dict:
    """Decide whether a registry row admits an algorithm.

    A row is admitted only when all of the following hold:
      * the full signature is complete and its derived key equals ``signature_key``
      * ``admission`` is exactly ``EXACT_ADMITTED``
      * ``exact_sha256`` is a 64-hex artefact hash
      * ``dispatch_evidence`` is non-empty
    """
    signature = signature_from_entry(entry)
    if signature is None:
        return {"admitted": False, "code": "ENTRY_SIGNATURE_INCOMPLETE", "entry": entry.get("solution_id")}
    problems = signature.validate()
    if problems:
        return {"admitted": False, "code": "ENTRY_SIGNATURE_INVALID",
                "problems": problems, "entry": entry.get("solution_id")}
    declared_key = str(entry.get("signature_key") or "")
    derived_key = signature.key()
    if declared_key != derived_key:
        return {"admitted": False, "code": "SIGNATURE_KEY_NOT_DERIVED",
                "declared": declared_key, "derived": derived_key,
                "entry": entry.get("solution_id")}
    if str(entry.get("admission") or "") != "EXACT_ADMITTED":
        return {"admitted": False, "code": "ENTRY_NOT_ADMITTED",
                "admission": entry.get("admission"), "entry": entry.get("solution_id")}
    if not _HEX64.match(str(entry.get("exact_sha256") or "")):
        return {"admitted": False, "code": "ENTRY_EXACT_HASH_MISSING",
                "entry": entry.get("solution_id")}
    if not str(entry.get("dispatch_evidence") or "").strip():
        return {"admitted": False, "code": "ENTRY_DISPATCH_EVIDENCE_MISSING",
                "entry": entry.get("solution_id")}
    return {"admitted": True, "code": "ADMITTED_EXACT", "entry": entry.get("solution_id"),
            "signature_key": derived_key}


def load_solution_table(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        return {"schema": SCHEMA + "/table", "source": str(path), "status": "ABSENT",
                "entries": [], "header": []}
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            header = list(reader.fieldnames or [])
            entries = []
            for row in reader:
                if not any(str(value or "").strip() for value in row.values()):
                    continue
                entries.append({key: (value.strip() if isinstance(value, str) else value)
                                for key, value in row.items()})
    except OSError as exc:
        raise GuardError(LAYER, "SOLUTION_TABLE_UNREADABLE", "solution table cannot be read",
                         {"path": str(path), "error": str(exc)}) from exc
    status = "LOADED" if entries else "EMPTY"
    return {"schema": SCHEMA + "/table", "source": str(path), "status": status,
            "entries": entries, "header": header}


def table_summary(table: dict) -> dict:
    entries = table.get("entries", [])
    results = [entry_admission(entry) for entry in entries]
    admitted = [r for r in results if r["admitted"]]
    return {
        "schema": SCHEMA + "/summary",
        "source": table.get("source"),
        "status": table.get("status"),
        "entries": len(entries),
        "with_signature_key": sum(1 for e in entries if str(e.get("signature_key") or "").strip()),
        "admitted_entries": len(admitted),
        "admissions": results,
        "nonempty_does_not_mean_admitted": True,
    }


def lookup_solution(table: dict, signature: GemmSignature) -> dict:
    """Resolve a call signature.

    Returns ``{"status": ..., "fallback": ...}``.  Only ``ADMITTED_EXACT`` may
    be described as an admitted algorithm; every other status means stock.
    """
    if signature is None:
        return {"status": "SIGNATURE_INCOMPLETE", "fallback": "STOCK",
                "errors": [{"field": "*", "code": "SIGNATURE_ABSENT"}]}
    problems = signature.validate()
    if problems:
        return {"status": "SIGNATURE_INCOMPLETE", "fallback": "STOCK", "errors": problems}
    key = signature.key()
    for entry in table.get("entries", []):
        if str(entry.get("signature_key") or "") != key:
            continue
        admission = entry_admission(entry)
        if admission["admitted"]:
            return {"status": "ADMITTED_EXACT", "fallback": None, "entry": entry,
                    "signature_key": key}
        return {"status": "ENTRY_NOT_ADMITTED", "fallback": "STOCK",
                "admission": admission, "signature_key": key}
    return {"status": "NO_MATCH_STOCK_FALLBACK", "fallback": "STOCK", "signature_key": key}


def require_admitted(result: dict) -> dict:
    if result.get("status") != "ADMITTED_EXACT":
        raise GuardError(LAYER, "ALGORITHM_NOT_ADMITTED",
                         "no admitted algorithm for this signature; stock stays active",
                         {"lookup": result})
    return result
