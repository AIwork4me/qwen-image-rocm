#!/usr/bin/env python3
"""Regenerate ARTIFACT_MANIFEST.json for the package tree.

Run from the package root or pass --root.  The manifest excludes itself and
transient files (__pycache__, *.pyc, *.tmp) and records every shipped file plus
the evidence directory.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate the QIR-XTX artifact manifest")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--out", default=None)
    parser.add_argument("--timestamp", default=None, help="ISO8601 timestamp override")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    output = Path(args.out) if args.out else root / "ARTIFACT_MANIFEST.json"
    stamp = args.timestamp or datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    data = manifest.build_manifest(root, generated_at=stamp)
    output.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "schema": "qir-xtx-manifest-regeneration/1",
        "status": "WRITTEN",
        "manifest": str(output),
        "file_count": data["file_count"],
        "evidence_files": data["evidence"]["entry_count"],
        "generated_at": stamp,
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
