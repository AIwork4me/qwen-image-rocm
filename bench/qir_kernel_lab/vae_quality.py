"""VAE image-quality evaluation vs an untiled reference (QIR-1.2).

Metrics: MAE, PSNR, SSIM (gaussian), LPIPS-AlexNet, max |diff|, colour means,
and seam-band statistics on pre-declared tiled boundaries.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim


def load(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    return a


def lpips_pair(a, b, net="alex"):
    import lpips

    fn = lpips.LPIPS(net=net, verbose=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fn = fn.to(dev).eval()
    ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(dev) * 2 - 1
    tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).to(dev) * 2 - 1
    with torch.no_grad():
        v = fn(ta, tb).item()
    del fn
    return v


def seam_stats(diff, tile):
    step = tile - 64 if tile else 0
    if not step:
        return None
    h, w, _ = diff.shape
    bands = []
    for x in range(step, w, step):
        lo, hi = max(0, x - 8), min(w, x + 8)
        bands.append(diff[:, lo:hi].max())
    for y in range(step, h, step):
        lo, hi = max(0, y - 8), min(h, y + 8)
        bands.append(diff[lo:hi].max())
    return {
        "seam_max_abs": float(max(bands)) if bands else 0.0,
        "global_max_abs": float(diff.max()),
        "seam_bands": len(bands),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--candidates", required=True, help="tag=path,tag=path")
    ap.add_argument("--tiles", default="", help="tag=tile_size,...")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = load(a.ref)
    tiles = {}
    for spec in [s for s in a.tiles.split(",") if s]:
        k, _, v = spec.partition("=")
        tiles[k] = int(v)
    rows = []
    for spec in a.candidates.split(","):
        tag, _, path = spec.partition("=")
        cand = load(path)
        d = np.abs(cand - ref)
        mse = float((d**2).mean())
        psnr = float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))
        row = {
            "tag": tag,
            "path": path,
            "mae": float(d.mean()),
            "max_abs": float(d.max()),
            "psnr_db": psnr,
            "ssim": float(
                ssim(ref, cand, channel_axis=2, data_range=1.0, gaussian_weights=True, sigma=1.5)
            ),
            "lpips_alex": lpips_pair(ref, cand),
            "ref_mean_rgb": [round(float(x), 5) for x in ref.reshape(-1, 3).mean(0)],
            "cand_mean_rgb": [round(float(x), 5) for x in cand.reshape(-1, 3).mean(0)],
        }
        if tag in tiles:
            row["seam"] = seam_stats(d, tiles[tag])
        rows.append(row)
        print(json.dumps(row))
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1)
    print("VAE_QUALITY_DONE", a.out)


if __name__ == "__main__":
    main()
