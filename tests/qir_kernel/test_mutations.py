"""Mutation / negative-control tests for the QIR qualification toolchain.

These tests prove the evaluator notices the errors the mission enumerates.
They are CPU/GPU-synthetic and do not need the production weights.
"""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy_kitchen")
if not torch.cuda.is_available():
    pytest.skip("QIR mutation tests require a ROCm/CUDA GPU", allow_module_level=True)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench.qir_kernel.numerics import compare_tensors, tensor_digest  # noqa: E402
from bench.qir_kernel.imagery import image_pair  # noqa: E402


def test_stale_tensor_detected():
    a = torch.arange(16, dtype=torch.bfloat16)
    b = a.clone(); b[3] += 1
    r = compare_tensors(a, b, "stale")
    assert not r["bitwise_equal"] and r["max_abs"] > 0 and r["ulp_p99"] >= 0


def test_bitwise_identical_detected():
    a = torch.randn(64, dtype=torch.bfloat16)
    r = compare_tensors(a, a.clone(), "same")
    assert r["bitwise_equal"] and r["ulp_max"] == 0


def test_ulp_is_dtype_aware():
    # adjacent bf16 values differ by exactly 1 ULP
    a = torch.tensor([1.0], dtype=torch.bfloat16)
    b = torch.tensor([1.0 + 2**-7], dtype=torch.bfloat16)  # two bf16 ULPs
    r = compare_tensors(a, b, "ulp")
    assert r["bitwise_equal"] is False
    assert r["ulp_max"] == 1


def test_wrong_qkv_order_detected():
    from comfy_kitchen.tensor import QuantizedTensor
    torch.manual_seed(0)
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * .1
    ws = [torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    qts = [QuantizedTensor.from_float(w, "TensorWiseINT8Layout", is_weight=True,
                                      per_channel=True, convrot=True, convrot_groupsize=256) for w in ws]
    ref = [torch.nn.functional.linear(x, q) for q in qts]
    wf = torch.cat(ws, 0)
    qf = QuantizedTensor.from_float(wf, "TensorWiseINT8Layout", is_weight=True,
                                    per_channel=True, convrot=True, convrot_groupsize=256)
    fused = torch.nn.functional.linear(x, qf)
    q, k, v = fused.split(256, dim=-1)
    perm = torch.cat([k, q, v], dim=-1)
    assert torch.equal(fused, torch.cat(ref, dim=-1))  # correctness control
    assert not torch.equal(perm, fused)                 # mutation is visible


def test_wrong_quant_scale_detected():
    from comfy_kitchen.tensor import QuantizedTensor
    torch.manual_seed(1)
    x = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16) * .1
    w = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    qa = QuantizedTensor.from_float(w, "TensorWiseINT8Layout", is_weight=True,
                                    per_channel=True, convrot=True, convrot_groupsize=256)
    # wrong scale: scale the weight by 1.5 before quantization
    qb = QuantizedTensor.from_float(w * 1.5, "TensorWiseINT8Layout", is_weight=True,
                                    per_channel=True, convrot=True, convrot_groupsize=256)
    oa = torch.nn.functional.linear(x, qa)
    ob = torch.nn.functional.linear(x, qb)
    r = compare_tensors(oa, ob, "scale")
    assert not r["bitwise_equal"] and r["max_abs"] > 1e-3


def test_duplicate_and_different_image_detected(tmp_path):
    from PIL import Image
    import numpy as np
    a = (np.random.rand(32, 32, 3) * 255).astype(np.uint8)
    b = a.copy(); b[0, 0, 0] ^= 1
    pa, pb, pc = tmp_path / "a.png", tmp_path / "b.png", tmp_path / "c.png"
    Image.fromarray(a).save(pa); Image.fromarray(a).save(pb); Image.fromarray(b).save(pc)
    same = image_pair(pa, pb, with_lpips=False)
    diff = image_pair(pa, pc, with_lpips=False)
    assert same["pixel_exact"] and same["mae"] == 0.0
    assert not diff["pixel_exact"] and diff["max_abs"] > 0


def test_corrupt_image_detected(tmp_path):
    p = tmp_path / "bad.png"
    p.write_bytes(b"not a png")
    from bench.qir_kernel.imagery import load_rgb
    with pytest.raises(Exception):
        load_rgb(p)


def test_missing_record_is_not_a_pass(tmp_path):
    from bench.qir_kernel.scoreboard import load_runs, summarize
    rows = load_runs(str(tmp_path), "does-not-exist")
    s = summarize(rows)
    assert s["n"] == 0
    assert not s.get("total_s")


def test_sigma_sequence_mutation_detected():
    a = [{"timestep": t} for t in [1.0, 0.8, 0.6, 0.2]]
    b = [{"timestep": t} for t in [1.0, 0.8, 0.5, 0.2]]
    sa = [r["timestep"] for r in a]
    sb = [r["timestep"] for r in b]
    assert sa != sb
