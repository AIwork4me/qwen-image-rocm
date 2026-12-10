#!/usr/bin/env python3
"""Emit SDK_IDENTITY_CONTRACT.json from the code that enforces it."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import identity  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit the SDK identity contract")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = Path(args.out) if args.out else root / "SDK_IDENTITY_CONTRACT.json"
    contract = identity.sdk_identity_contract()
    output.write_text(json.dumps(contract, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"schema": contract["schema"], "status": "WRITTEN",
                      "out": str(output)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
