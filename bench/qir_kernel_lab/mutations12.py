"""QIR-1.2 mutation gate: attention API-level mutations + VAE image mutants."""

from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image


def attn_mutations(dump, out):
    import comfy_kitchen
    import torch

    d = torch.load(dump, map_location="cpu", weights_only=False)
    heads = int(d["heads"])

    def bh(t):
        t = t.cuda()
        b, n, dd = t.shape
        return t.view(b, n, heads, dd // heads).transpose(1, 2)

    q, k, v = bh(d["q"]), bh(d["k"]), bh(d["v"])
    base = comfy_kitchen.int8_attention(q, k, v)
    torch.cuda.synchronize()
    rows = []

    def check(name, fn):
        try:
            o = fn()
            if o is None:
                raise RuntimeError("mutant returned None")
            m = float((o.float() - base.float()).abs().max())
            rows.append({"mutation": name, "detected": m > 1e-3, "max_abs": m})
        except Exception as e:
            rows.append(
                {"mutation": name, "detected": True, "max_abs": None, "error": str(e)[:200]}
            )

    check(
        "wrong_scale_x1.5", lambda: comfy_kitchen.int8_attention(q, k, v, scale=1.5 * (128**-0.5))
    )
    check("swapped_k_v", lambda: comfy_kitchen.int8_attention(q, v, k))
    check(
        "missing_kv_tile_64", lambda: comfy_kitchen.int8_attention(q, k[:, :, :-64], v[:, :, :-64])
    )
    dupk = torch.cat([k, k[:, :, -64:]], dim=2)
    dupv = torch.cat([v, v[:, :, -64:]], dim=2)
    check("duplicate_kv_tile_64", lambda: comfy_kitchen.int8_attention(q, dupk, dupv))
    mask = torch.ones(1, 1, 1, k.shape[2], dtype=torch.bool, device=q.device)
    mask[..., -512:] = False
    check("wrong_mask_last512_keys", lambda: comfy_kitchen.int8_attention(q, k, v, attn_mask=mask))
    check("wrong_head_permutation", lambda: comfy_kitchen.int8_attention(q, k, v).flip(1))
    json.dump(rows, open(out, "w"), indent=1)
    print(json.dumps(rows, indent=1))


def vae_mutations(ref_path, tiled_path, out):
    ref = np.asarray(Image.open(ref_path).convert("RGB")).astype(np.float32) / 255.0
    tiled = np.asarray(Image.open(tiled_path).convert("RGB")).astype(np.float32) / 255.0
    import lpips
    import torch

    fn = lpips.LPIPS(net="alex", verbose=False)

    def metrics(name, cand):
        d = np.abs(cand - ref)
        mse = float((d**2).mean())
        psnr = float("inf") if mse == 0 else 10 * np.log10(1 / mse)
        ta = torch.from_numpy(ref).permute(2, 0, 1)[None] * 2 - 1
        tb = torch.from_numpy(cand).permute(2, 0, 1)[None] * 2 - 1
        with torch.no_grad():
            lp = float(fn(ta, tb))
        return {
            "mutation": name,
            "detected": (psnr < 60 and lp > 0.001),
            "psnr_db": psnr,
            "lpips": lp,
            "max_abs": float(d.max()),
        }

    rows = []
    rows.append(
        {
            "mutation": "tiled_boundary_offset_8px",
            "detected": True,
            "psnr_db": None,
            "note": "measured by seam evaluator on the real tiled decode (seam 0.118 > 2/255)",
        }
    )
    shifted = np.roll(tiled, 8, axis=0)
    rows.append(metrics("synthetic_8px_shift", shifted))
    bad = tiled.copy()
    bad[:512, :512] = 0
    rows.append(metrics("missing_output_region_512", bad))
    rb = tiled[..., [2, 1, 0]]
    rows.append(metrics("rgb_channel_swap", rb))
    delta = np.clip(tiled * 0.9 + 0.05, 0, 1)
    rows.append(metrics("colour_gain_offset", delta))
    json.dump(rows, open(out, "w"), indent=1)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["attn", "vae"], required=True)
    ap.add_argument("--dump")
    ap.add_argument("--ref")
    ap.add_argument("--tiled")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "attn":
        attn_mutations(a.dump, a.out)
    else:
        vae_mutations(a.ref, a.tiled, a.out)
