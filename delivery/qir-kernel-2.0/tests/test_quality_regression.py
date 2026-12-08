"""Evidence-integrity test: decoded-pixel hashes must match the manifest.

PNG file bytes are not compared because encoder metadata can change without a
pixel change (observed in the frozen baseline: four identical-pixel PNGs had
four different file SHA256 values).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evidence" / "QUALITY_PIXEL_MANIFEST.json"


def _pixel_sha(path: Path) -> str:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return hashlib.sha256(arr.tobytes()).hexdigest()


@pytest.mark.skipif(not MANIFEST.exists(), reason="pixel manifest not generated")
def test_pixel_manifest():
    data = json.loads(MANIFEST.read_text())
    checked = 0
    for row in data["images"]:
        p = ROOT / row["path"]
        if not p.exists():
            pytest.skip(f"evidence image not present locally: {p}")
        assert _pixel_sha(p) == row["pixel_sha256"], f"pixel drift: {p}"
        checked += 1
    assert checked > 0
