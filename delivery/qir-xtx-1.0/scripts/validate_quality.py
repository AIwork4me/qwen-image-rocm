#!/usr/bin/env python3
"""Raw-byte quality validation between two artefacts (fail closed).

Exit codes: 0 exact, 2 usage/read error, 5 not bit-exact.
"""

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="QIR-XTX raw-byte quality validation")
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--expect-sha256", default=None,
                        help="optional expected sha256 for the reference")
    args = parser.parse_args()

    reference = Path(args.reference)
    candidate = Path(args.candidate)
    for path in (reference, candidate):
        if not path.is_file():
            print(json.dumps({"schema": "qir-xtx-quality/2", "status": "READ_ERROR",
                              "error": "file does not exist", "path": str(path)}, indent=1))
            return 2

    reference_sha = sha256_file(reference)
    candidate_sha = sha256_file(candidate)
    exact = reference_sha == candidate_sha
    if args.expect_sha256 and reference_sha != args.expect_sha256:
        exact = False
    output = {
        "schema": "qir-xtx-quality/2",
        "reference": str(reference),
        "candidate": str(candidate),
        "reference_bytes": reference.stat().st_size,
        "candidate_bytes": candidate.stat().st_size,
        "reference_sha256": reference_sha,
        "candidate_sha256": candidate_sha,
        "raw_bytes_equal": reference_sha == candidate_sha,
        "expected_sha256_match": (reference_sha == args.expect_sha256
                                  if args.expect_sha256 else None),
        "admission": "EXACT" if exact else "NOT_ADMITTED_EXACT",
        "note": "raw-byte equality is necessary, not sufficient, for a product claim",
    }
    print(json.dumps(output, indent=1))
    return 0 if exact else 5


if __name__ == "__main__":
    raise SystemExit(main())
