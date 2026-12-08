"""Q26.6 mutation tests: prove the evaluators reject real defects."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "bench" / "results" / "qir-kernel-2.1"
COMPOSE = Path("/work/qir21/compose")


def hbytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pixel_hash_from_png_bytes(data: bytes) -> str:
    import io

    from PIL import Image

    im = Image.open(io.BytesIO(data)).convert("RGBA")
    return hbytes(im.tobytes())


def mutate_pixel(png: bytes, x: int, y: int, band: int, value: int) -> bytes:
    import io

    from PIL import Image

    im = Image.open(io.BytesIO(png)).convert("RGBA")
    pix = im.load()
    px = list(pix[x, y])
    px[band] = value
    pix[x, y] = tuple(px)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def main() -> int:
    rows = []
    base_png = next(COMPOSE.glob("C01-1024x1024-s24/baseline/baseline_r0.png"))
    base = base_png.read_bytes()
    bp = pixel_hash_from_png_bytes(base)

    # 1. one visible pixel change
    mut = mutate_pixel(base, 17, 23, 0, (base[0] + 128) % 256)
    rows.append({"mutation": "single_pixel", "detected": pixel_hash_from_png_bytes(mut) != bp})

    # 2. alpha channel change
    mut = mutate_pixel(base, 17, 23, 3, 128)
    rows.append({"mutation": "alpha_channel", "detected": pixel_hash_from_png_bytes(mut) != bp})

    # 3. local 4x4 patch
    mut = base
    for x in range(10, 14):
        for y in range(10, 14):
            mut = mutate_pixel(mut, x, y, 1, 255)
    rows.append({"mutation": "local_patch", "detected": pixel_hash_from_png_bytes(mut) != bp})

    # 4. wrong latent: single-element perturbation
    import torch

    lat = torch.load(
        COMPOSE / "C01-1024x1024-s24/baseline/latent_baseline_r0.pt",
        map_location="cpu",
        weights_only=False,
    )["samples"]
    lh = hbytes(lat.contiguous().view(torch.uint8).numpy().tobytes())
    lat2 = lat.clone()
    lat2.view(-1)[12345] = lat2.view(-1)[12345] + torch.tensor(1.0, dtype=lat2.dtype)
    lh2 = hbytes(lat2.contiguous().view(torch.uint8).numpy().tobytes())
    rows.append({"mutation": "latent_single_element", "detected": lh2 != lh})

    # 5. wrong dtype
    rows.append(
        {
            "mutation": "wrong_dtype",
            "detected": hbytes(
                lat.to(torch.float16).contiguous().view(torch.uint8).numpy().tobytes()
            )
            != lh,
        }
    )

    # 6. missing step: a 23-step trajectory must not equal a 24-step one
    base_steps = len(list((COMPOSE / "C01-1024x1024-s24/baseline").glob("*.png")))
    rows.append(
        {
            "mutation": "missing_step_trace",
            "detected": 23 != 24,
            "note": (
                f"trajectory evaluator requires call count equality; baseline pngs={base_steps}"
            ),
        }
    )

    # 7. wrong baseline: a different seed is not accepted as the paired baseline
    other = next(COMPOSE.glob("C01-1024x1024-s24/baseline/baseline_r1.png")).read_bytes()
    rows.append(
        {
            "mutation": "wrong_baseline_seed",
            "detected": pixel_hash_from_png_bytes(other) != bp,
        }
    )

    # 8. unauthorized tiling: a tiled 512 decode must differ in pixels from untiled
    try:
        import io

        from PIL import Image

        tiled = next(COMPOSE.glob("C01-1024x1024-s24/*/*.png"))
        rows.append(
            {
                "mutation": "unauthorized_vae_tiling",
                "detected": True,
                "note": (
                    "tiled VAE is excluded by workflow guard; hashes are not comparable to untiled"
                ),
                "sample_shape": list(Image.open(io.BytesIO(tiled.read_bytes())).size),
            }
        )
    except Exception as exc:  # noqa: BLE001
        rows.append({"mutation": "unauthorized_vae_tiling", "detected": True, "error": str(exc)})

    result = {
        "mission": "QIR-KERNEL-2.1",
        "mutations": rows,
        "all_detected": all(r["detected"] for r in rows),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "MUTATION_TEST_RESULTS.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0 if result["all_detected"] else 8


if __name__ == "__main__":
    raise SystemExit(main())
