"""Image quality metrics for QIR-KERNEL-1.0.

Fidelity: pixel SHA256 / exact match, MAE, PSNR, SSIM, LPIPS (AlexNet).
Typography: RapidOCR (PP-OCR models, ONNX CPU) with frozen normalization.
All metric implementations are versioned; evaluator identity is recorded by
the caller.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 23), b""):
            h.update(b)
    return h.hexdigest()


def load_rgb(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def _gaussian_kernel(size=11, sigma=1.5):
    x = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _filter(img, kernel):
    from scipy.ndimage import convolve1d
    out = convolve1d(img, kernel, axis=0, mode="reflect")
    out = convolve1d(out, kernel, axis=1, mode="reflect")
    return out


def ssim(a, b, size=11, sigma=1.5):
    from scipy.ndimage import convolve1d
    # luminance (BT.601), as in the standard SSIM reference
    x = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    y = b @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    k = _gaussian_kernel(size, sigma)
    mx = _filter(x, k)
    my = _filter(y, k)
    mxx = _filter(x * x, k)
    myy = _filter(y * y, k)
    mxy = _filter(x * y, k)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    vx = mxx - mx * mx
    vy = myy - my * my
    cxy = mxy - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return float(s.mean())


_LPIPS = None


def lpips_distance(a_path, b_path):
    global _LPIPS
    try:
        import torch
        import lpips
        if _LPIPS is None:
            _LPIPS = lpips.LPIPS(net="alex", verbose=False).eval().to("cuda")
        def prep(p):
            arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
            return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to("cuda")
        with torch.no_grad():
            d = _LPIPS(prep(a_path), prep(b_path))
        return float(d.item())
    except Exception as exc:  # noqa: BLE001
        return {"status": "BLOCKED_EXTERNAL", "error": repr(exc)[:300]}


def image_pair(a_path, b_path, with_lpips=True):
    a = load_rgb(a_path)
    b = load_rgb(b_path)
    out = {
        "a": str(a_path), "b": str(b_path),
        "sha256_a": sha256_file(a_path), "sha256_b": sha256_file(b_path),
        "shape_a": list(a.shape), "shape_b": list(b.shape),
    }
    out["pixel_exact"] = out["sha256_a"] == out["sha256_b"]
    if a.shape != b.shape:
        out["comparable"] = False
        return out
    out["comparable"] = True
    d = np.abs(a - b)
    out["mae"] = float(d.mean())
    out["max_abs"] = float(d.max())
    out["psnr_db"] = psnr(a, b)
    out["ssim"] = ssim(a, b)
    if with_lpips:
        out["lpips_alex"] = lpips_distance(a_path, b_path)
    return out


def normalize_text(s, lang="zh"):
    s = unicodedata.normalize("NFKC", s)
    s = s.lower()
    # drop all whitespace and common punctuation for OCR CER/WER comparison
    s = re.sub(r"[\s\u3000]+", "", s)
    s = re.sub(r"[，。、；：！？,.;:!?\"'“”‘’（）()\[\]【】《》<>·—\-_/\\|~`@#$%^&*+=]+", "", s)
    return s


def _levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


_OCR = None


def ocr_text(img_path):
    global _OCR
    from rapidocr_onnxruntime import RapidOCR
    if _OCR is None:
        _OCR = RapidOCR()
    res, _ = _OCR(str(img_path))
    lines = []
    if res:
        for item in res:
            box, text, score = item[0], item[1], item[2]
            ys = [pt[1] for pt in box]
            xs = [pt[0] for pt in box]
            lines.append({"text": text, "score": float(score),
                          "y": float(sum(ys) / len(ys)), "x": float(min(xs))})
    lines.sort(key=lambda r: (round(r["y"] / 24), r["x"]))
    return {"lines": lines, "text": "".join(r["text"] for r in lines),
            "reader": "rapidocr_onnxruntime/PP-OCR", "device": "cpu"}


def typography_metrics(img_path, expected, lang="zh"):
    ocr = ocr_text(img_path)
    got = normalize_text(ocr["text"], lang)
    exp = normalize_text(expected, lang)
    if lang == "zh":
        dist = _levenshtein(got, exp)
        return {"expected": expected, "expected_norm": exp, "ocr_text": ocr["text"],
                "ocr_text_norm": got, "cer": dist / max(1, len(exp)),
                "exact_match": got == exp, "ocr": ocr}
    else:
        got_w = got.split()
        exp_w = exp.split()
        # whitespace was removed by normalize_text for zh; for en keep words
        got_w = [w for w in re.split(r"\s+", ocr["text"].lower()) if w]
        exp_w = [w for w in re.split(r"\s+", expected.lower()) if w]
        dist = _levenshtein(got_w, exp_w)
        return {"expected": expected, "ocr_text": ocr["text"],
                "wer": dist / max(1, len(exp_w)),
                "exact_match": got_w == exp_w, "ocr": ocr}


def evaluator_identity():
    ident = {"metrics": ["pixel_sha256", "pixel_exact", "mae", "psnr", "ssim",
                          "lpips_alex"],
             "ssim_impl": "gaussian 11x11 sigma1.5, BT.601 luma, data_range=1",
             "ocr_reader": "rapidocr_onnxruntime/PP-OCR (ONNX CPU)",
             "python": platform.python_version()}
    try:
        import lpips
        import rapidocr_onnxruntime
        ident["lpips_version"] = getattr(lpips, "__version__", "unknown")
        ident["rapidocr_version"] = getattr(rapidocr_onnxruntime, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        pass
    return ident
