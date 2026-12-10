
#!/usr/bin/env python3
"""Preflight: read-only environment check. Exit 0 only if the target is supported."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import guard

def main():
    ap = argparse.ArgumentParser(description="QIR-XTX preflight (read-only)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--require-rocm-major", default="10", help="comma list, default 10")
    a = ap.parse_args()
    majors = tuple(x.strip() for x in a.require_rocm_major.split(",") if x.strip())
    try:
        gi = guard.check_hardware(majors)
        ri = guard.runtime_identity()
        out = {"status": "PASS", "gpu": gi, "runtime": ri,
               "expected": {"arch": guard.EXPECTED_ARCH, "min_vram_gib": guard.EXPECTED_MIN_VRAM_GIB,
                            "rocm_major": list(majors)}}
        rc = 0
    except guard.GuardError as e:
        out = {"status": "FAIL", "layer": e.layer, "message": e.message, "detail": e.detail}
        rc = 2
    print(json.dumps(out, indent=1) if a.json else out)
    return rc

if __name__ == "__main__":
    raise SystemExit(main())
