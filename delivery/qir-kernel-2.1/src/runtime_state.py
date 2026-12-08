"""Inspection of PyTorch's process-level TunableOp state.

Facts established from the exact PyTorch build source (torch 2.10.0 ROCm,
commit 3d3aa833db84eed6b7f5595cb5f162c2f78300a4):

* The TuningContext/TuningResultsManager are process singletons.
* The manager is initialised once, lazily, on the first TunableOp GEMM (or
  explicit get_results()).  Initialisation reads the filename in effect at
  that moment (default: ``tunableop_results.csv`` with the device ordinal
  inserted, e.g. ``tunableop_results0.csv``).
* ``read_file()`` merges entries; an existing entry for the same
  (op_signature, params_signature) wins and the newly read entry is ignored.
* There is no public API to clear or restore the manager.
* ``PYTORCH_TUNABLEOP_ENABLED=1`` forces TunableOp on even after
  ``enable(False)``; ``PYTORCH_TUNABLEOP_TUNING=0`` forces tuning off.

Consequences encoded here: activation only happens in a *pristine* state.
Any pre-existing result, forced-enable environment variable, or readable
default cache file is a conflict.  After a partially failed activation the
process is marked TAINTED and a fresh worker is required for guaranteed stock
behaviour.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

TUNING_ENV = (
    "PYTORCH_TUNABLEOP_ENABLED",
    "PYTORCH_TUNABLEOP_TUNING",
    "PYTORCH_TUNABLEOP_RECORD_UNTUNED",
    "PYTORCH_TUNABLEOP_FILENAME",
    "PYTORCH_TUNABLEOP_UNTUNED_FILENAME",
)

_ACTIVATION_LOCK = threading.RLock()


@dataclass
class StateSnapshot:
    tunable_available: bool
    enabled: bool
    tuning_enabled: bool
    filename: str
    results: list[tuple[str, str, str, float]] = field(default_factory=list)
    env: dict[str, str | None] = field(default_factory=dict)
    cache_files: list[str] = field(default_factory=list)
    cache_conflicts: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def result_count(self) -> int:
        return len(self.results)

    def digest(self) -> str:
        blob = "\n".join("|".join(str(x) for x in row) for row in self.results)
        return hashlib.sha256(blob.encode()).hexdigest()

    def to_dict(self) -> dict:
        return {
            "tunable_available": self.tunable_available,
            "enabled": self.enabled,
            "tuning_enabled": self.tuning_enabled,
            "filename": self.filename,
            "result_count": self.result_count,
            "results_digest": self.digest(),
            "env": dict(self.env),
            "cache_files": list(self.cache_files),
            "cache_conflicts": list(self.cache_conflicts),
            "errors": list(self.errors),
        }


def activation_lock() -> threading.RLock:
    """Process-local lock used for the whole activation transaction."""
    return _ACTIVATION_LOCK


def tunable_env() -> dict[str, str | None]:
    return {k: os.environ.get(k) for k in TUNING_ENV}


def _default_cache_candidates() -> list[Path]:
    cwd = Path.cwd()
    out = [cwd / "tunableop_results.csv", cwd / "tunableop_results0.csv"]
    env = os.environ.get("PYTORCH_TUNABLEOP_FILENAME")
    if env:
        p = Path(env)
        out.append(p)
        if "%d" in env:
            out.append(Path(env.replace("%d", "0")))
    return out


def _has_gemm_rows(path: Path) -> bool:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return False
    for line in text.splitlines():
        if line.startswith(("Gemm", "ScaledGemm", "GemmStrided")):
            return True
    return False


def cache_conflicts() -> tuple[list[str], list[str]]:
    seen: list[str] = []
    conflicts: list[str] = []
    for p in _default_cache_candidates():
        key = str(p)
        if key in seen:
            continue
        seen.append(key)
        if p.exists() and _has_gemm_rows(p):
            conflicts.append(key)
    return seen, conflicts


def probe(probe_manager: bool = True) -> StateSnapshot:
    """Return the live state.  With probe_manager, initialise the manager on a
    non-existent sentinel path so that no user cache file is read as a side
    effect of inspection.  The previous filename is restored afterwards."""
    env = tunable_env()
    cache_files, conflicts = cache_conflicts()
    try:
        import torch.cuda.tunable as tunable
    except Exception as exc:  # noqa: BLE001
        return StateSnapshot(
            tunable_available=False,
            enabled=False,
            tuning_enabled=False,
            filename="",
            env=env,
            cache_files=cache_files,
            cache_conflicts=conflicts,
            errors=[f"tunable import failed: {exc}"],
        )

    snap = StateSnapshot(
        tunable_available=True,
        enabled=bool(tunable.is_enabled()),
        tuning_enabled=bool(tunable.tuning_is_enabled()),
        filename=str(tunable.get_filename()),
        env=env,
        cache_files=cache_files,
        cache_conflicts=conflicts,
    )
    if not probe_manager:
        return snap
    original = snap.filename
    sentinel = Path(tempfile.gettempdir()) / "qir21_tunableop_probe_absent.csv"
    if sentinel.exists():
        sentinel.unlink(missing_ok=True)
    try:
        tunable.set_filename(str(sentinel))
        rows = tunable.get_results()
        snap.results = sorted((str(a), str(b), str(c), float(d)) for a, b, c, d in rows)
    except Exception as exc:  # noqa: BLE001
        snap.errors.append(f"state probe failed: {exc}")
    finally:
        try:
            tunable.set_filename(original)
        except Exception as exc:  # noqa: BLE001
            snap.errors.append(f"filename restore failed: {exc}")
    # Re-read flags: probing may have initialised the lazy manager.
    snap.enabled = bool(tunable.is_enabled())
    snap.tuning_enabled = bool(tunable.tuning_is_enabled())
    return snap


def forced_stock_impossible(snap: StateSnapshot) -> bool:
    """True when the environment makes enable(False) unable to restore stock."""
    return snap.env.get("PYTORCH_TUNABLEOP_ENABLED") == "1"
