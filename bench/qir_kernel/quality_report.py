"""Paired image-quality report for QIR runs (fidelity + typography OCR)."""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bench.qir_kernel import imagery  # noqa: E402

EXPECTED = {
    "p3-poster-text": {
        "zh": (
            "电影海报设计，主标题文字「星际远航」，副标题文字「2026年10月30日 全球上映」，"
            "画面是深空中的巨型飞船与绚丽星云，标题文字清晰锐利、排版居中"
        ),
        "title": "星际远航",
        "subtitle": "2026年10月30日 全球上映",
    }
}


def pairs(dir_a, dir_b):
    a = {Path(p).name: p for p in glob.glob(str(Path(dir_a) / "*.png"))}
    b = {Path(p).name: p for p in glob.glob(str(Path(dir_b) / "*.png"))}
    out = []
    for name in sorted(set(a) & set(b)):
        if "warmup" in name or "cold" in name:
            continue
        out.append((name, a[name], b[name]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline raw PNG dir")
    ap.add_argument("--b", required=True, help="candidate raw PNG dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-lpips", action="store_true")
    args = ap.parse_args()
    rows = []
    for name, pa, pb in pairs(args.a, args.b):
        r = imagery.image_pair(pa, pb, with_lpips=not args.no_lpips)
        r["name"] = name
        r["prompt"] = name.split("-seed")[0].rsplit("-r", 1)[0]
        if name.startswith("p3-poster-text"):
            exp = EXPECTED["p3-poster-text"]
            r["ocr_a"] = imagery.typography_metrics(pa, exp["title"], "zh")
            r["ocr_b"] = imagery.typography_metrics(pb, exp["title"], "zh")
            r["ocr_a"]["expected"] = exp["title"]
            r["ocr_b"]["expected"] = exp["title"]
        rows.append(r)

    def agg(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return {"n": len(vals), "median": statistics.median(vals) if vals else None,
                "min": min(vals) if vals else None, "max": max(vals) if vals else None}

    summary = {
        "a": args.a, "b": args.b, "pairs": len(rows),
        "pixel_exact_count": sum(1 for r in rows if r.get("pixel_exact")),
        "psnr_db": agg("psnr_db"), "ssim": agg("ssim"), "mae": agg("mae"),
        "lpips_alex": agg("lpips_alex"),
        "rows": rows,
        "evaluator": imagery.evaluator_identity(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(
        {k: v for k, v in summary.items() if k not in ("rows", "evaluator")},
        indent=2, default=str,
    ))
    for r in rows:
        print(f"{r['name']:38s} exact={r.get('pixel_exact')} mae={r.get('mae'):.5f} "
              f"psnr={r.get('psnr_db'):.2f} ssim={r.get('ssim'):.5f} "
              f"lpips={r.get('lpips_alex')}")


if __name__ == "__main__":
    main()
