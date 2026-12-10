#!/usr/bin/env python3
"""Verify ARTIFACT_MANIFEST.json, failing closed on every violation.

Exit codes: 0 verified, 2 usage error, 6 manifest verification failure.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import manifest  # noqa: E402
from qir_xtx.errors import GuardError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the QIR-XTX artifact manifest")
    parser.add_argument("--manifest", default=str(Path(__file__).resolve().parents[1] / "ARTIFACT_MANIFEST.json"))
    parser.add_argument("--root", default=None)
    parser.add_argument("--expected-file-count", type=int, default=None)
    parser.add_argument("--expected-evidence-count", type=int, default=None)
    parser.add_argument("--scan", action="store_true", help="also fail on unlisted package files")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    root = Path(args.root) if args.root else manifest_path.parent
    try:
        result = manifest.verify_manifest(
            manifest_path,
            root=root,
            expected_file_count=args.expected_file_count,
            expected_evidence_count=args.expected_evidence_count,
            scan_extra=args.scan,
        )
    except GuardError as exc:
        print(json.dumps({
            "schema": "qir-xtx-manifest-verification/1",
            "status": "MANIFEST_REJECTED",
            "code": exc.code,
            "message": exc.message,
            "detail": exc.detail,
        }, indent=1, ensure_ascii=False))
        return 6
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
