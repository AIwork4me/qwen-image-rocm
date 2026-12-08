"""Physical numerical tests for the exact GEMM lookup table.

Run on a qualified gfx1100 W7900-class machine:
    pytest -q tests/test_gemm_numerics.py

The test computes stock PyTorch GEMM hashes *before* enabling TunableOp, then
enables the shipped CSV and requires every qualified shape to be bitwise equal,
with tuning disabled.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

WEIGHTS = Path("/opt/work/models/diffusion_models/qwen_image_2.1_bf16.safetensors")
SHAPES = json.loads((ROOT / "configs" / "qualified_shapes.json").read_text())["shapes"]


def _device_ok():
    if not torch.cuda.is_available():
        return False
    p = torch.cuda.get_device_properties(0)
    return p.gcnArchName.split(":")[0] == "gfx1100" and 51e9 < p.total_memory < 52e9


pytestmark = pytest.mark.skipif(not _device_ok(), reason="requires gfx1100 48GiB W7900-class")


def _hash(t) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def _weight_for(role: str):
    from safetensors import safe_open

    if "gate" in role:
        key = "transformer_blocks.0.img_mlp.gate_up.weight"
    elif "down" in role:
        key = "transformer_blocks.0.img_mlp.out.weight"
    else:
        key = "transformer_blocks.0.attn.to_q.weight"
    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:
        return f.get_tensor(key).to("cuda", torch.bfloat16).contiguous()


@pytest.fixture(scope="module")
def stock_hashes():
    from src.gemm_dispatch import enable_exact_gemm

    enable_exact_gemm(mode="off")
    out = {}
    for key, spec in SHAPES.items():
        mr, nr, k = (int(x) for x in key.split("x"))
        tokens = nr
        w = _weight_for(spec["role"])
        assert tuple(w.shape) == (mr, k), (key, tuple(w.shape))
        g = torch.Generator(device="cuda").manual_seed(2026)
        x = torch.randn((tokens, k), device="cuda", dtype=torch.float32, generator=g)
        x = x.to(torch.bfloat16).contiguous()
        y = torch.mm(x, w.t())
        out[key] = (_hash(y), tokens, k, mr)
        del w, x, y
        torch.cuda.empty_cache()
    return out


def test_qualified_shapes_bitwise(stock_hashes):
    from src.gemm_dispatch import enable_exact_gemm

    st = enable_exact_gemm(mode="on")
    assert st.enabled, st.reason
    import torch.cuda.tunable as tunable

    assert not tunable.tuning_is_enabled(), "tuning must be disabled on a qualified process"
    for key, spec in SHAPES.items():
        ref_hash, tokens, k, mr = stock_hashes[key]
        w = _weight_for(spec["role"])
        g = torch.Generator(device="cuda").manual_seed(2026)
        x = torch.randn((tokens, k), device="cuda", dtype=torch.float32, generator=g)
        x = x.to(torch.bfloat16).contiguous()
        y = torch.mm(x, w.t())
        assert _hash(y) == ref_hash, f"{key} is not bitwise identical"
        del w, x, y
        torch.cuda.empty_cache()


def test_unknown_shape_is_stock(stock_hashes):
    from src.gemm_dispatch import enable_exact_gemm

    enable_exact_gemm(mode="off")
    g = torch.Generator(device="cuda").manual_seed(11)
    w = torch.randn((100, 37), device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)
    x = torch.randn((12345, 37), device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)
    ref = _hash(torch.mm(x, w.t()))
    st = enable_exact_gemm(mode="on")
    assert st.enabled
    got = _hash(torch.mm(x, w.t()))
    assert got == ref, "unknown shape must stay on the stock path"


def test_csv_validator_rejects_wrong_stack(tmp_path):
    import shutil

    from src.gemm_dispatch import enable_exact_gemm

    root = tmp_path / "pkg"
    shutil.copytree(ROOT / "configs", root / "configs")
    csv = root / "configs" / "gemm_exact_w7900_linux.csv"
    text = csv.read_text().replace(
        "Validator,ROCBLAS_VERSION,5.2.0.dabb6df2b9", "Validator,ROCBLAS_VERSION,0.0.0-bogus"
    )
    csv.write_text(text)
    st = enable_exact_gemm(mode="on", config_dir=root / "configs")
    assert not st.enabled
    assert "rejected" in st.reason or "validator" in st.reason
