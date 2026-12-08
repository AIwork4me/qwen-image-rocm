"""Strict parser for PyTorch TunableOp solution CSVs (QIR exact-GEMM tables).

The parser is intentionally stricter than PyTorch's reader: malformed,
truncated, duplicated or over-specified rows are rejected before any global
TunableOp state is touched.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

VALIDATOR_KEYS = (
    "PT_VERSION",
    "HIP_VERSION",
    "HIPBLASLT_VERSION",
    "GCN_ARCH_NAME",
    "ROCBLAS_VERSION",
)
PARAM_RE = re.compile(
    r"^(?P<ta>[tnTN])(?P<tb>[tnTN])_"
    r"(?P<m>\d+)_(?P<n>\d+)_(?P<k>\d+)_ld_"
    r"(?P<lda>\d+)_(?P<ldb>\d+)_(?P<ldc>\d+)$"
)
SOLUTION_RE = re.compile(r"^Gemm_(Rocblas|Hipblaslt)_-?\d+$")


@dataclass
class TableRow:
    op: str
    params: str
    m: int
    n: int
    k: int
    lda: int
    ldb: int
    ldc: int
    solution: str
    time_ms: float

    @property
    def shape_key(self) -> str:
        return f"{self.m}x{self.n}x{self.k}"

    @property
    def key(self) -> tuple[str, str]:
        return (self.op, self.params)


@dataclass
class SolutionTable:
    path: str
    sha256: str
    validators: dict[str, str] = field(default_factory=dict)
    rows: list[TableRow] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def by_key(self) -> dict[tuple[str, str], TableRow]:
        return {r.key: r for r in self.rows}

    def summary(self) -> dict:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "entries": len(self.rows),
            "validators": dict(self.validators),
            "errors": list(self.errors),
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_table(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_validators: dict[str, str] | None = None,
    expected_op: str = "GemmTunableOp_BFloat16_TN",
    expected_entries: int | None = None,
    require_terminating_newline: bool = True,
) -> SolutionTable:
    path = Path(path)
    table = SolutionTable(path=str(path), sha256="")
    if not path.exists():
        table.errors.append(f"CSV missing: {path}")
        return table
    raw = path.read_bytes()
    table.sha256 = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and table.sha256 != expected_sha256:
        table.errors.append(f"CSV sha256 mismatch: live={table.sha256} expected={expected_sha256}")
    if b"\x00" in raw:
        table.errors.append("CSV contains NUL bytes (corrupt/truncated)")
    if require_terminating_newline and raw and not raw.endswith(b"\n"):
        table.errors.append("CSV does not end with a newline (likely truncated)")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        table.errors.append(f"CSV is not UTF-8: {exc}")
        return table

    seen_keys: set[tuple[str, str]] = set()
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split(",")
        if parts[0] == "Validator":
            if len(parts) != 3:
                table.errors.append(f"line {lineno}: malformed validator row")
                continue
            key = parts[1]
            if key in table.validators:
                table.errors.append(f"line {lineno}: duplicate validator {key}")
                continue
            if key not in VALIDATOR_KEYS:
                table.errors.append(f"line {lineno}: unknown validator {key}")
                continue
            table.validators[key] = parts[2]
            continue
        if len(parts) != 4:
            table.errors.append(f"line {lineno}: expected 4 fields, got {len(parts)}")
            continue
        op, params, solution, time_s = parts
        if op != expected_op:
            table.errors.append(f"line {lineno}: unexpected op signature {op!r}")
            continue
        m = PARAM_RE.match(params)
        if not m:
            table.errors.append(f"line {lineno}: malformed params {params!r}")
            continue
        vals = {k: int(v) for k, v in m.groupdict().items() if k not in ("ta", "tb")}
        if m.group("ta").lower() != "t" or m.group("tb").lower() != "n":
            table.errors.append(f"line {lineno}: layout must be TN, got {params[:2]}")
        if vals["m"] <= 0 or vals["n"] <= 0 or vals["k"] <= 0:
            table.errors.append(f"line {lineno}: non-positive GEMM shape")
        if vals["lda"] != vals["k"] or vals["ldb"] != vals["k"] or vals["ldc"] != vals["m"]:
            table.errors.append(
                f"line {lineno}: leading dimensions violate TN contract "
                f"(expected lda=k={vals['k']}, ldb=k={vals['k']}, ldc=m={vals['m']})"
            )
        if not SOLUTION_RE.match(solution):
            table.errors.append(f"line {lineno}: unsupported solution name {solution!r}")
        try:
            time_ms = float(time_s)
        except ValueError:
            table.errors.append(f"line {lineno}: non-numeric time {time_s!r}")
            continue
        if time_ms < 0 or time_ms != time_ms or time_ms == float("inf"):
            table.errors.append(f"line {lineno}: invalid time {time_s!r}")
        key = (op, params)
        if key in seen_keys:
            table.errors.append(f"line {lineno}: duplicate GEMM key {params}")
            continue
        seen_keys.add(key)
        table.rows.append(
            TableRow(
                op=op,
                params=params,
                m=vals["m"],
                n=vals["n"],
                k=vals["k"],
                lda=vals["lda"],
                ldb=vals["ldb"],
                ldc=vals["ldc"],
                solution=solution,
                time_ms=time_ms,
            )
        )

    missing = [k for k in VALIDATOR_KEYS if k not in table.validators]
    extra = [k for k in table.validators if k not in VALIDATOR_KEYS]
    if missing:
        table.errors.append(f"missing validators: {missing}")
    if extra:
        table.errors.append(f"unexpected validators: {extra}")
    if expected_validators is not None:
        for key, want in expected_validators.items():
            got = table.validators.get(key)
            if got != str(want):
                table.errors.append(f"validator {key}: table={got} expected={want}")
    if expected_entries is not None and len(table.rows) != expected_entries:
        table.errors.append(
            f"entry count mismatch: table={len(table.rows)} expected={expected_entries}"
        )
    return table


def qualified_shape_keys(qualified_shapes_path: Path) -> set[str]:
    blob = json.loads(Path(qualified_shapes_path).read_text())
    return set(blob.get("shapes", {}))
