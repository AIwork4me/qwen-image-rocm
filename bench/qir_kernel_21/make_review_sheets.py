"""Create A|D side-by-side human review sheets from composition outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

SRC = Path("/work/qir21/compose")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default="/work/qwen-image-rocm/delivery/qir-kernel-2.1/HUMAN_REVIEW_PACKAGE",
    )
    ap.add_argument("--max-width", type=int, default=1400)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sheets = []
    for tagdir in sorted(SRC.glob("C*")):
        a = tagdir / "baseline" / "baseline_r0.png"
        d = tagdir / "combined" / "combined_r0.png"
        if not (a.exists() and d.exists()):
            continue
        ia = Image.open(a).convert("RGBA")
        id_ = Image.open(d).convert("RGBA")
        scale = min(1.0, (args.max_width / 2 - 10) / ia.width)
        w = int(ia.width * scale)
        h = int(ia.height * scale)
        ia = ia.resize((w, h), Image.LANCZOS)
        id_ = id_.resize((w, h), Image.LANCZOS)
        sheet = Image.new("RGBA", (2 * w + 20, h + 30), (16, 16, 16, 255))
        sheet.paste(ia, (10, 30), ia)
        sheet.paste(id_, (w + 10, 30), id_)
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), f"A stock | {tagdir.name}", fill=(255, 255, 255, 255))
        draw.text((w + 12, 8), "D combined", fill=(255, 255, 255, 255))
        name = f"{tagdir.name}_A_D.jpg"
        sheet.convert("RGB").save(out / name, quality=92)
        sheets.append(name)
    print("review sheets", len(sheets), "->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
