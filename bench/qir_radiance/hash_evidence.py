#!/usr/bin/env python3
"""Write EVIDENCE_MANIFEST.json with SHA-256 for every file under bench/results/qir-radiance-0.1."""
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "bench" / "results" / "qir-radiance-0.1"


def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = []
    for p in sorted(RES.iterdir()):
        if p.is_file() and p.name != "EVIDENCE_MANIFEST.json":
            files.append({"path": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)})
    obj = {
        "schema": "qir-radiance-evidence-manifest/1",
        "root": "bench/results/qir-radiance-0.1",
        "files": files,
    }
    out = RES / "EVIDENCE_MANIFEST.json"
    out.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(obj, indent=1))


if __name__ == "__main__":
    main()
