import hashlib
import json
import math
import os
import sys

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_fn

base = sys.argv[1] if len(sys.argv) > 1 else "/opt/work/qir_upstream/results/pass1"
rows = []


def sha_t(t):
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


for res in ["1024", "2048"]:
    outs = {}
    for arm in ["A", "B", "C"]:
        p = os.path.join(base, f"out_{arm}_{res}.pt")
        outs[arm] = torch.load(p, map_location="cpu", weights_only=False)
    ref = outs["A"]
    if ref.ndim == 5:
        ref = ref.reshape(-1, ref.shape[-3], ref.shape[-2], ref.shape[-1])
    for arm in ["B", "C"]:
        x = outs[arm]
        if x.ndim == 5:
            x = x.reshape(-1, x.shape[-3], x.shape[-2], x.shape[-1])
        d = (x.float() - ref.float()).abs()
        rel = torch.linalg.vector_norm(x.float() - ref.float()) / torch.linalg.vector_norm(
            ref.float()
        ).clamp_min(1e-30)
        raw_equal = torch.equal(x, ref)
        a = np.clip(255.0 * ref.numpy(), 0, 255).astype(np.uint8)
        b = np.clip(255.0 * x.numpy(), 0, 255).astype(np.uint8)
        pix_equal = bool(np.array_equal(a, b))
        mae = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).mean())
        mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        psnr = float("inf") if mse == 0 else float(10 * math.log10(255.0**2 / mse))
        aa = a[0] if a.ndim == 4 else a
        bb = b[0] if b.ndim == 4 else b
        ssim = float(ssim_fn(aa, bb, channel_axis=2, data_range=255))
        alpha_a = a[0, ..., 3] if a.ndim == 4 else a[..., 3]
        alpha_b = b[0, ..., 3] if b.ndim == 4 else b[..., 3]
        alpha_equal = bool(np.array_equal(alpha_a, alpha_b))
        alpha_mae = float(np.abs(alpha_a.astype(np.int16) - alpha_b.astype(np.int16)).mean())
        # per-channel max abs pixel diff
        per_ch = [
            int(np.abs(a[..., i].astype(np.int16) - b[..., i].astype(np.int16)).max())
            for i in range(4)
        ]
        rows.append(
            dict(
                resolution=int(res),
                comparison=f"{arm}_vs_A",
                raw_bitwise=bool(raw_equal),
                raw_sha_ref=sha_t(ref),
                raw_sha=sha_t(x),
                max_abs_diff=float(d.max()),
                mean_abs_diff=float(d.mean()),
                rel_l2=float(rel),
                nan_count=int(torch.isnan(x).sum()),
                inf_count=int(torch.isinf(x).sum()),
                pixel_exact=pix_equal,
                pixel_mae=mae,
                psnr_db=psnr,
                ssim=ssim,
                alpha_exact=alpha_equal,
                alpha_mae=alpha_mae,
                per_channel_max_uint8_diff=per_ch,
                out_shape=list(x.shape),
                out_dtype=str(x.dtype),
            )
        )
        # in-range check
        rows[-1]["out_min"] = float(x.min())
        rows[-1]["out_max"] = float(x.max())
json.dump(rows, open(os.path.join(base, "numerical_scoreboard.json"), "w"), indent=1)
for r in rows:
    print(
        r["comparison"],
        r["resolution"],
        "raw_bitwise",
        r["raw_bitwise"],
        "pix_exact",
        r["pixel_exact"],
        "psnr",
        r["psnr_db"],
        "ssim",
        r["ssim"],
        "alpha",
        r["alpha_exact"],
        "maxdiff",
        r["max_abs_diff"],
    )
# also A/B/C self-hash table
for res in ["1024", "2048"]:
    for arm in ["A", "B", "C"]:
        t = torch.load(
            os.path.join(base, f"out_{arm}_{res}.pt"), map_location="cpu", weights_only=False
        )
        print("sha", res, arm, sha_t(t)[:32])
