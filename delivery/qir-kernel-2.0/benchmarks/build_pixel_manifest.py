#!/usr/bin/env python3
"""Build the decoded-pixel identity manifest for measured A/B pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def pixel_sha(path: Path) -> str:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run",
        action="append",
        required=True,
        help="LABEL=DIR (DIR must contain record_base.json/record_exact.json)",
    )
    ap.add_argument("--out", default="evidence/QUALITY_PIXEL_MANIFEST.json")
    a = ap.parse_args()
    rows = []
    for spec in a.run:
        label, d = spec.split("=", 1)
        d = Path(d)
        rec_b = json.loads((d / "record_base.json").read_text())["rounds"][-1]
        rec_e = json.loads((d / "record_exact.json").read_text())["rounds"][-1]
        pb = d / f"base_r{rec_b['round']}.png"
        pe = d / f"exact_r{rec_e['round']}.png"
        hb, he = pixel_sha(pb), pixel_sha(pe)
        rows.append(
            {
                "label": label,
                "base_path": str(pb),
                "exact_path": str(pe),
                "base_pixel_sha256": hb,
                "exact_pixel_sha256": he,
                "pixel_exact": hb == he,
                "base_file_sha256": hashlib.sha256(pb.read_bytes()).hexdigest(),
                "exact_file_sha256": hashlib.sha256(pe.read_bytes()).hexdigest(),
            }
        )
    flat = []
    for r in rows:
        flat.append(
            {
                "path": r["base_path"],
                "pixel_sha256": r["base_pixel_sha256"],
                "arm": "base",
                "label": r["label"],
            }
        )
        flat.append(
            {
                "path": r["exact_path"],
                "pixel_sha256": r["exact_pixel_sha256"],
                "arm": "exact",
                "label": r["label"],
            }
        )
    out = {
        "schema_version": 1,
        "note": "decoded RGB pixel hashes; PNG file hashes are metadata-dependent",
        "pairs": rows,
        "images": flat,
    }
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps({"pairs": len(rows), "all_exact": all(r["pixel_exact"] for r in rows)}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
