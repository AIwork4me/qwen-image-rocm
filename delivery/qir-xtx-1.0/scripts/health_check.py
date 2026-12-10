
#!/usr/bin/env python3
"""Meaningful health check: one status per layer, never a single rc=0 for everything."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import guard

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--solutions", default=None)
    a = ap.parse_args()
    r = guard.health(Path(a.manifest) if a.manifest else None, Path(a.solutions) if a.solutions else None)
    print(json.dumps(r.to_dict(), indent=1))
    layers = r.to_dict()
    failed = [k for k, v in layers.items() if v == "FAIL"]
    return 1 if failed else 0

if __name__ == "__main__":
    raise SystemExit(main())
