"""Pytest configuration for the QIR-XTX delivery package.

Two environment adaptations, both visible in the evidence:

1. The package is importable without installation (``src`` on ``sys.path``).
2. ``tmp_path`` is redirected into the workspace.  The sandbox's shared temp
   directory contains an inaccessible leftover ``pytest-of-*`` basetemp from an
   earlier run, so the default factory cannot create per-test directories.  The
   override keeps every test artefact inside the workspace and deletes it
   afterwards; it does not change what the tests assert.
"""

import shutil
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TMP_BASE = ROOT / ".pytest-tmp"


@pytest.fixture
def tmp_path():
    TMP_BASE.mkdir(parents=True, exist_ok=True)
    path = TMP_BASE / f"case-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
