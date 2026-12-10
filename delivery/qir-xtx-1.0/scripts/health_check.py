#!/usr/bin/env python3
"""Layered health check: one status per layer, never a single rc=0 for everything.

Exit codes
----------
0   every layer PASS (no qualified host exists in this build)
1   at least one layer FAIL
2   no FAIL, but at least one layer is not established / not configured /
    not implemented / not admitted, or product admission is not established
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import guard  # noqa: E402

NOT_ESTABLISHED = {
    "NOT_ESTABLISHED", "NOT_RUN", "NOT_CONFIGURED", "NOT_VERIFIED",
    "NOT_IMPLEMENTED", "EMPTY", "ABSENT", "LOADED_NOT_ADMITTED",
    "STOCK_ONLY", "TAINTED", "SDK_IDENTITY_NOT_ESTABLISHED",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="QIR-XTX layered health check")
    parser.add_argument("--manifest", default=None, help="ARTIFACT_MANIFEST.json to verify")
    parser.add_argument("--solutions", default=None, help="signature-keyed solution registry")
    parser.add_argument("--receipt", default=None, help="dispatch receipt JSON")
    parser.add_argument("--out", default=None, help="write the JSON report to this path")
    args = parser.parse_args()

    receipt = None
    if args.receipt:
        receipt_path = Path(args.receipt)
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            print(json.dumps({"status": "FAIL", "layer": "dispatch",
                              "error": f"receipt unreadable: {exc}"}, indent=1))
            return 1

    report = guard.health(
        Path(args.manifest) if args.manifest else None,
        Path(args.solutions) if args.solutions else None,
        receipt,
    )
    data = report.to_dict()
    text = json.dumps(data, indent=1, ensure_ascii=False, default=str)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)

    layers = {key: value for key, value in data.items() if key != "detail"}
    failed = [key for key, value in layers.items() if value == "FAIL"]
    unresolved = [key for key, value in layers.items()
                  if isinstance(value, str) and value in NOT_ESTABLISHED]
    if failed:
        print("HEALTH: FAIL " + ",".join(sorted(failed)), file=sys.stderr)
        return 1
    if unresolved or data.get("product_qualified") != "PASS":
        print("HEALTH: NOT_ESTABLISHED " + ",".join(sorted(unresolved)), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
