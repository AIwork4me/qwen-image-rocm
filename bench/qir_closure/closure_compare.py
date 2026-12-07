# ruff: noqa: E402
import csv
import hashlib
import json
import math
import os

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_fn

base = "/opt/work/qir_upstream/results/f01_outputs"
outdir = "/opt/work/qir12/artifacts/closure_f01"
os.makedirs(outdir, exist_ok=True)


def sha(t):
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


rows = []
rgba = []
for r in [1024, 1536, 2048]:
    off = torch.load(f"{base}/out_q{r}_off.pt", map_location="cpu", weights_only=False)
    on = torch.load(f"{base}/out_q{r}_on.pt", map_location="cpu", weights_only=False)
    if off.ndim == 5:
        off = off.reshape(-1, off.shape[-3], off.shape[-2], off.shape[-1])
    if on.ndim == 5:
        on = on.reshape(-1, on.shape[-3], on.shape[-2], on.shape[-1])
    d = (on.float() - off.float()).abs()
    rows.append(
        dict(
            res=r,
            raw_bitwise=bool(torch.equal(on, off)),
            sha_off=sha(off),
            sha_on=sha(on),
            max_abs=float(d.max()),
            mean_abs=float(d.mean()),
            rel_l2=float(
                torch.linalg.vector_norm(on.float() - off.float())
                / torch.linalg.vector_norm(off.float()).clamp_min(1e-30)
            ),
            nan=int(torch.isnan(on).sum()),
            inf=int(torch.isinf(on).sum()),
            shape=json.dumps(list(on.shape)),
            dtype=str(on.dtype),
        )
    )
    a = np.clip(255.0 * off.numpy(), 0, 255).astype(np.uint8)
    b = np.clip(255.0 * on.numpy(), 0, 255).astype(np.uint8)
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    psnr = float("inf") if mse == 0 else float(10 * math.log10(255**2 / mse))
    ssim = float(ssim_fn(a[0], b[0], channel_axis=2, data_range=255))
    for ch, name in enumerate(["R", "G", "B", "A"]):
        cd = (on[..., ch].float() - off[..., ch].float()).abs()
        rgba.append(
            dict(
                res=r,
                channel=name,
                max_abs=float(cd.max()),
                mean_abs=float(cd.mean()),
                rel_l2=float(
                    torch.linalg.vector_norm(on[..., ch].float() - off[..., ch].float())
                    / torch.linalg.vector_norm(off[..., ch].float()).clamp_min(1e-30)
                ),
                pixel_exact=bool(np.array_equal(a[..., ch], b[..., ch])),
                pixel_mae=float(
                    np.abs(a[..., ch].astype(np.int16) - b[..., ch].astype(np.int16)).mean()
                ),
            )
        )
    rows[-1].update(
        pixel_exact=bool(np.array_equal(a, b)),
        pixel_mae=float(np.abs(a.astype(np.float64) - b.astype(np.float64)).mean()),
        psnr_db=psnr,
        ssim=ssim,
        alpha_exact=bool(np.array_equal(a[..., 3], b[..., 3])),
    )
json.dump(rows, open(f"{outdir}/VAE_FLOAT_RGBA_COMPARISON.json", "w"), indent=1)
with open(f"{outdir}/VAE_OPERATOR_NUMERICAL_MATRIX.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
with open(f"{outdir}/VAE_FLOAT_RGBA_COMPARISON.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rgba[0].keys()))
    w.writeheader()
    w.writerows(rgba)
# stage hashes + dispatch receipts
stages = []
receipts = []
for r in [1024, 1536, 2048]:
    off = json.load(open(f"/opt/work/qir_upstream/results/closure_stage/q{r}_off.json"))
    on = json.load(open(f"/opt/work/qir_upstream/results/closure_stage/q{r}_on.json"))
    for name in sorted(set(off["stages"]) | set(on["stages"])):
        so = off["stages"].get(name)
        sn = on["stages"].get(name)
        stages.append(
            dict(
                res=r,
                stage=name,
                off_sha=so["sha"][0] if so else None,
                on_sha=sn["sha"][0] if sn else None,
                calls_off=so["calls"] if so else 0,
                calls_on=sn["calls"] if sn else 0,
                stage_bitwise=bool(so and sn and so["sha"] == sn["sha"]),
            )
        )
    receipts.append(
        dict(
            res=r,
            guard_calls=on["guard_stats"]["calls"],
            eligible=on["guard_stats"]["eligible"],
            rejected=on["guard_stats"]["rejected"],
            reasons=on["guard_stats"]["reasons"],
            actual_fast_path_calls=on["guard_stats"]["eligible"],
            fallback_calls=on["guard_stats"]["rejected"],
            baseline_conv3d=off["guard_stats"]["calls"],
        )
    )
with open(f"{outdir}/VAE_DECODER_STAGE_HASHES.jsonl", "w") as f:
    for s in stages:
        f.write(json.dumps(s) + "\n")
with open(f"{outdir}/VAE_DISPATCH_RECEIPTS.jsonl", "w") as f:
    for s in receipts:
        f.write(json.dumps(s) + "\n")
json.dump(receipts, open(f"{outdir}/F01_dispatch_receipts.json", "w"), indent=1)
for r in rows:
    print(
        r["res"],
        "raw",
        r["raw_bitwise"],
        "pixel",
        r["pixel_exact"],
        "psnr",
        r["psnr_db"],
        "ssim",
        r["ssim"],
        "alpha",
        r["alpha_exact"],
    )
print(receipts)
print("stage all bitwise", all(s["stage_bitwise"] for s in stages), "n", len(stages))
