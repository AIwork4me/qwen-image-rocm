#!/usr/bin/env python3
"""Run the health-check mutation suite and write HEALTH_CHECK_MUTATION_RESULTS.json."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import mutation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the QIR-XTX health mutation suite")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = Path(args.out) if args.out else root / "HEALTH_CHECK_MUTATION_RESULTS.json"
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    result = mutation.run_mutation_suite(generated_at=stamp)
    output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=1))
    return 0 if result["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
