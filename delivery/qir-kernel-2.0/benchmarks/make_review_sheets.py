#!/usr/bin/env python3
"""Create blind A/B review sheets from measured baseline/exact PNG pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw


def load(path: Path, width: int = 512) -> Image.Image:
    im = Image.open(path).convert("RGB")
    h = max(1, round(im.height * width / im.width))
    return im.resize((width, h), Image.LANCZOS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="LABEL=DIR")
    ap.add_argument("--out", default="HUMAN_REVIEW_PACKAGE")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = []
    for spec in a.run:
        label, d = spec.split("=", 1)
        d = Path(d)
        rb = json.loads((d / "record_base.json").read_text())["rounds"][-1]
        re_ = json.loads((d / "record_exact.json").read_text())["rounds"][-1]
        pb = d / f"base_r{rb['round']}.png"
        pe = d / f"exact_r{re_['round']}.png"
        # Randomize which measured arm is called A without hiding the truth in the key.
        flip = hashlib.sha256(label.encode()).digest()[0] % 2 == 1
        pa, pc = (pe, pb) if flip else (pb, pe)
        ia, ic = load(pa), load(pc)
        sheet = Image.new("RGB", (ia.width * 2 + 8, max(ia.height, ic.height) + 24), "white")
        sheet.paste(ia, (0, 24))
        sheet.paste(ic, (ia.width + 8, 24))
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 6), "A", fill="black")
        draw.text((ia.width + 16, 6), "B", fill="black")
        p = out / f"{label}_AB.png"
        sheet.save(p)
        key.append({"label": label, "sheet": str(p), "A": str(pa), "B": str(pc)})
    (out / "REVIEW_KEY.json").write_text(json.dumps(key, indent=2) + "\n")
    (out / "README_CN.md").write_text(
        "# 人工盲测包（QIR-KERNEL-2.0）\n\n"
        "每个 `*_AB.png` 是同一提示词/种子/分辨率下的 A/B 两张图。\n\n"
        "**重要：本目录中所有 A/B 对在解码像素上逐位一致**（见 "
        "../evidence/QUALITY_PIXEL_MANIFEST.json）。因此人工评审在这些点上"
        "不可能看出差异；人工评审仍需要覆盖未测量的编辑/长提示词/文字任务，"
        "状态为 `HUMAN_REVIEW_PENDING`。\n\n"
        "`REVIEW_KEY.json` 记录 A/B 对应的真实臂，供评审组织者使用；"
        "评审者只看 `*_AB.png`。\n"
    )
    print(f"wrote {len(key)} sheets to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
