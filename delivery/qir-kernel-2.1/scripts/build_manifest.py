#!/usr/bin/env python3
"""Build ARTIFACT_MANIFEST.json for the delivery package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    skip = {"ARTIFACT_MANIFEST.json"}
    files = {}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel in skip or rel.startswith("HUMAN_REVIEW_PACKAGE/"):
            continue
        if "__pycache__" in rel or rel.endswith(".pyc"):
            continue
        files[rel] = sha(p)
    out = {
        "mission": "QIR-KERNEL-2.1",
        "package": "delivery/qir-kernel-2.1",
        "file_count": len(files),
        "sha256": files,
        "solution_table_sha256": files.get("configs/gemm_exact_w7900_linux.csv"),
        "source_runtime": (
            "torch 2.10.0+rocm7.2.4.git3d3aa833 / ComfyUI b5a432157de6b8884f81104cd02926adf4d597e4"
        ),
    }
    (ROOT / "ARTIFACT_MANIFEST.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("manifest files", len(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
