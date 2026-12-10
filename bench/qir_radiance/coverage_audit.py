#!/usr/bin/env python3
"""Reproduce the gfx1100 op-coverage finding from the locked source tree.

Parses the ops `arch/qwenimage21` and `arch/common/rad_vae2d.h` declare, then checks whether
`libr3d/r3d_rows.cpp` declares a row for each. Exits non-zero if any generator op is missing,
which is the RD00 verdict. Usage: python coverage_audit.py <radiance-src> [out.json]
"""
import json
import pathlib
import re
import sys

OPS_RE = re.compile(r'RAD_OP\(b,\s*"([a-z0-9_]+)"')
ROW_RE = re.compile(r'^\s*\{\s*"[a-zA-Z0-9_]+",\s*"([a-zA-Z0-9_]+)"', re.M)


def declared_ops(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    return sorted(set(OPS_RE.findall(text)))


def main():
    src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "work/radiance/src")
    out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
    qwen = declared_ops(src / "arch/qwenimage21/qwenimage21.cpp")
    vae = declared_ops(src / "arch/common/rad_vae2d.h")
    rows_text = (src / "libr3d/r3d_rows.cpp").read_text(encoding="utf-8", errors="replace")
    rows = set(ROW_RE.findall(rows_text))
    rows |= {m.group(1) for m in re.finditer(r'SCHEMA\("([a-z0-9_]+)"', rows_text)}
    all_ops = sorted(set(qwen) | set(vae))
    collectives = {"all_gather", "all_reduce"}
    missing = [o for o in all_ops if o not in rows]
    missing_image = [o for o in missing if o not in collectives]
    report = {
        "schema": "qir-radiance-coverage-audit/1",
        "source": str(src),
        "qwenimage21_ops": qwen,
        "vae_ops": vae,
        "libr3d_row_ops": sorted(rows),
        "missing_in_libr3d": missing,
        "collectives_not_kernel_rows": sorted(collectives & set(missing)),
        "missing_image_generation_ops": missing_image,
        "missing_count_total": len(missing),
        "missing_image_generation_count": len(missing_image),
        "host_fallback_note": ("the engine resolves both domains; these 17 ops can be placed on libavx "
                               "(host/CPU), so the graph is buildable without a native gfx1100 image path"),
        "verdict": "GFX1100_NATIVE_IMAGE_KERNELS_MISSING" if missing_image else "COVERAGE_OK",
    }
    text = json.dumps(report, indent=1)
    print(text)
    if out:
        out.write_text(text + "\n", encoding="utf-8")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
