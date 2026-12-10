
#!/usr/bin/env python3
"""Raw-byte quality validation between two artefacts (fail closed)."""
import argparse, hashlib, json
from pathlib import Path

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference"); ap.add_argument("candidate")
    a = ap.parse_args()
    hr, hc = sha(a.reference), sha(a.candidate)
    ok = hr == hc
    print(json.dumps({"reference": a.reference, "candidate": a.candidate,
                      "reference_sha256": hr, "candidate_sha256": hc,
                      "raw_bytes_equal": ok, "admission": "EXACT" if ok else "NOT_ADMITTED_EXACT"}, indent=1))
    return 0 if ok else 5

if __name__ == "__main__":
    raise SystemExit(main())
