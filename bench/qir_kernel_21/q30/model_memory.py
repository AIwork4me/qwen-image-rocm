#!/usr/bin/env python3
"""BF16 residency accounting for Qwen-Image 2.1 (header-only, no tensor load)."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

MODEL = Path("/opt/work/models/diffusion_models/qwen_image_2.1_bf16.safetensors")
VAE = Path("/opt/work/models/vae/qwen_image_2.1_vae_bf16.safetensors")
OUT = Path(__file__).resolve().parents[3] / "bench" / "results" / "qir-kernel-2.1" / "q30-hipblaslt"


def header(path: Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def bytes_of(t):
    return t["data_offsets"][1] - t["data_offsets"][0]


def role(key: str) -> str:
    if re.search(r"transformer_blocks\.\d+\.attn\.to_[qkv]\.weight$", key):
        return "qkv"
    if re.search(r"transformer_blocks\.\d+\.attn\.to_out\.0\.weight$", key):
        return "attn_out"
    if re.search(r"transformer_blocks\.\d+\.img_mlp\.gate_up\.weight$", key):
        return "mlp_gate_up"
    if re.search(r"transformer_blocks\.\d+\.img_mlp\.out\.weight$", key):
        return "mlp_down"
    if re.search(r"transformer_blocks\.\d+\.", key):
        return "block_other"
    return "global"


def main() -> int:
    h = header(MODEL)
    rows = {k: v for k, v in h.items() if k != "__metadata__"}
    totals = {}
    per_block = {}
    shapes = {}
    for k, v in rows.items():
        r = role(k)
        b = bytes_of(v)
        totals[r] = totals.get(r, 0) + b
        m = re.search(r"transformer_blocks\.(\d+)\.", k)
        if m:
            per_block[int(m.group(1))] = per_block.get(int(m.group(1)), 0) + b
        shapes[k] = v["shape"]
    total = sum(totals.values())
    vh = header(VAE)
    vtotal = sum(
        bytes_of(v) for k, v in vh.items() if k != "__metadata__"
    )
    qkv_per_block = 3 * 4096 * 4096 * 2
    gate_per_block = 24576 * 4096 * 2
    down_per_block = 4096 * 12288 * 2
    out_per_block = 4096 * 4096 * 2
    blocks = len(per_block)
    payload = {
        "model": str(MODEL),
        "model_bytes": total,
        "model_gib": round(total / 2**30, 3),
        "vae_bytes": vtotal,
        "vae_gib": round(vtotal / 2**30, 3),
        "blocks": blocks,
        "role_bytes": {k: v for k, v in sorted(totals.items(), key=lambda x: -x[1])},
        "role_gib": {
            k: round(v / 2**30, 3) for k, v in sorted(totals.items(), key=lambda x: -x[1])
        },
        "per_block_gib": round(per_block[min(per_block)] / 2**30, 4),
        "per_block_expected_bytes": qkv_per_block + out_per_block + gate_per_block + down_per_block,
        "qkv": {
            "per_block_bytes": qkv_per_block,
            "all_blocks_bytes": qkv_per_block * blocks,
            "all_blocks_gib": round(qkv_per_block * blocks / 2**30, 3),
            "fused_duplicate_extra_gib": round(qkv_per_block * blocks / 2**30, 3),
        },
        "mlp": {
            "per_block_bytes": gate_per_block + down_per_block,
            "all_blocks_gib": round((gate_per_block + down_per_block) * blocks / 2**30, 3),
        },
        "qkv_fused_shape": [12288, 4096],
        "qkv_fused_bytes": 12288 * 4096 * 2,
        "workspace_note": (
            "The rocBLAS Tensile solution workspace is internal to the library and is not "
            "reported per solution by the public API. hipBLASLt reports workspaceSize only "
            "for candidates that were executed; the corrected run is blocked."
        ),
        "activation_examples_gib": {
            "x_4096x4096": round(4096 * 4096 * 2 / 2**30, 4),
            "y_4096x24576": round(4096 * 24576 * 2 / 2**30, 4),
            "qkv_fused_4096x12288": round(4096 * 12288 * 2 / 2**30, 4),
        },
        "guard": "The 24GB XTX budget must be checked with actual peak device memory, not by "
        "assuming the 48GB W7900 state transfers.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "BF16_MODEL_MEMORY.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
