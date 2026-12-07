"""Build paired human-review grids and native-resolution typography crops."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

from bench.qir_kernel import imagery


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 23), b""):
            h.update(b)
    return h.hexdigest()


def crop_text(p, pad=12):
    ocr = imagery.ocr_text(p)
    im = Image.open(p).convert("RGB")
    box = None
    for line in ocr["lines"]:
        # RapidOCR boxes were reduced to x/y in ocr_text; recompute full boxes
        pass
    # run RapidOCR again for full boxes
    from rapidocr_onnxruntime import RapidOCR
    res, _ = RapidOCR()(str(p))
    if not res:
        return im
    xs = [pt[0] for item in res for pt in item[0]]
    ys = [pt[1] for item in res for pt in item[0]]
    box = (max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad),
           min(im.width, int(max(xs)) + pad), min(im.height, int(max(ys)) + pad))
    return im.crop(box)


def grid(paths, labels, out, title):
    ims = [Image.open(p).convert("RGB") for p in paths]
    w = max(i.width for i in ims)
    h = max(i.height for i in ims)
    scale = 512 / w
    tw, th = int(w * scale), int(h * scale)
    cols = len(ims)
    canvas = Image.new("RGB", (cols * tw, th + 40), "white")
    d = ImageDraw.Draw(canvas)
    for i, (im, lab) in enumerate(zip(ims, labels)):
        canvas.paste(im.resize((tw, th), Image.LANCZOS), (i * tw, 40))
        d.text((i * tw + 8, 10), f"{title} | {lab}", fill="black")
    canvas.save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for seed in (42, 1337, 20261030):
        suffix = "r0" if seed == 42 else ("r1" if seed == 1337 else "r2")
        name = f"p3-poster-text-{seed}-{suffix}.png"
        a = Path(args.base) / name
        b = Path(args.cand) / name
        if not a.exists() or not b.exists():
            continue
        made.append(
            grid([str(a), str(b)], ["baseline", args.label], out / f"grid_p3_{seed}.png", "p3")
        )
        made.append(grid([str(crop_text(a)), str(crop_text(b))], ["baseline", args.label],
                         out / f"crop_p3_{seed}.png", "p3 text crop"))
    manifest = [{"file": str(p), "sha256": sha(p), "bytes": p.stat().st_size} for p in made]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
