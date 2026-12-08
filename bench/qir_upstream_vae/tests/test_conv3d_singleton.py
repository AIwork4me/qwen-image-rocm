"""QIR-UPSTREAM-VAE-1.0 correctness cases C01..C08 + mutation checks.

Pre-registered tolerances (before observing results):
  FP64 CPU reference:            rtol=1e-5, atol=1e-5
  BF16 HIP conv2d vs F.conv3d:  rtol=2e-2, atol=2e-2
No mock kernel is used; the real ComfyUI implementation under test is imported
from QIR_UPSTREAM_SRC and executed on the physical GPU.
"""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

SRC = os.environ["QIR_UPSTREAM_SRC"]
sys.path.insert(0, SRC)
from comfy.ldm.wan.vae import CausalConv3d  # noqa: E402
from comfy.ops import disable_weight_init, manual_cast  # noqa: E402

BF16_RTOL, BF16_ATOL = 2e-2, 2e-2
FP64_RTOL, FP64_ATOL = 1e-5, 1e-5
HIP = torch.version.hip is not None and torch.cuda.is_available()


class Conv2DCounter:
    def __init__(self, monkeypatch):
        self.n = 0
        self.orig = F.conv2d

        def wrapper(*a, **k):
            self.n += 1
            return self.orig(*a, **k)

        monkeypatch.setattr(F, "conv2d", wrapper)


def hip_conv(in_ch, out_ch, kt, **kw):
    c = disable_weight_init.Conv3d(
        in_ch, out_ch, (kt, 3, 3), device="cuda", dtype=torch.bfloat16, **kw
    )
    torch.nn.init.normal_(c.weight, std=0.1)
    if c.bias is not None:
        torch.nn.init.normal_(c.bias, std=0.1)
    return c


def ref_conv3d(x, c, weight=None, bias=None):
    return F.conv3d(
        x,
        c.weight if weight is None else weight,
        c.bias if bias is None else bias,
        c.stride,
        c.padding,
        c.dilation,
        c.groups,
    )


@pytest.mark.skipif(not HIP, reason="requires ROCm GPU")
def test_C01_t1_kt1_bf16_hits_conv2d_and_matches(monkeypatch):
    c = hip_conv(4, 6, 1, padding=(0, 1, 1))
    x = torch.randn(1, 4, 1, 9, 11, device="cuda", dtype=torch.bfloat16)
    cnt = Conv2DCounter(monkeypatch)
    out = c(x, autopad="causal_zero")
    assert cnt.n == 1, "C01 fast path not hit"
    ref = ref_conv3d(x, c)
    torch.testing.assert_close(out, ref, rtol=BF16_RTOL, atol=BF16_ATOL)
    # independent FP64 CPU mathematical reference
    ref64 = F.conv3d(
        x.double().cpu(),
        c.weight.double().cpu(),
        c.bias.double().cpu(),
        c.stride,
        c.padding,
        c.dilation,
        c.groups,
    )
    torch.testing.assert_close(out.double().cpu(), ref64, rtol=BF16_RTOL, atol=BF16_ATOL)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not HIP, reason="requires ROCm GPU")
def test_C02_t1_kt3_causal_zero_slices_last_frame(monkeypatch):
    c = CausalConv3d(4, 6, 3, padding=1, device="cuda", dtype=torch.bfloat16)
    torch.nn.init.normal_(c.weight, std=0.1)
    torch.nn.init.normal_(c.bias, std=0.1)
    x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
    cnt = Conv2DCounter(monkeypatch)
    out = c(x)  # cache_x is None, T=1 -> autopad=causal_zero
    assert cnt.n == 1, "C02 fast path not hit"
    # causal autopad uses the *last* temporal tap only
    ref = F.conv3d(x, c.weight[:, :, -1:], c.bias, (1, 1, 1), (0, 1, 1), (1, 1, 1), c.groups)
    torch.testing.assert_close(out, ref, rtol=BF16_RTOL, atol=BF16_ATOL)
    # using the first tap is a different function and must not match
    wrong = F.conv3d(x, c.weight[:, :, :1], c.bias, (1, 1, 1), (0, 1, 1), (1, 1, 1), c.groups)
    assert not torch.allclose(out.float(), wrong.float(), rtol=BF16_RTOL, atol=BF16_ATOL)


@pytest.mark.skipif(not HIP, reason="requires ROCm GPU")
def test_C03_stride_dilation_groups(monkeypatch):
    c = hip_conv(4, 6, 1, stride=(1, 2, 1), padding=(0, 2, 1), dilation=(1, 2, 1), groups=2)
    x = torch.randn(1, 4, 1, 11, 13, device="cuda", dtype=torch.bfloat16)
    cnt = Conv2DCounter(monkeypatch)
    out = c(x, autopad="causal_zero")
    assert cnt.n == 1
    torch.testing.assert_close(out, ref_conv3d(x, c), rtol=BF16_RTOL, atol=BF16_ATOL)
    # mutation: dropping groups/stride/dilation must be detected
    try:
        wrong = F.conv2d(x.squeeze(2), c.weight.squeeze(2), c.bias).unsqueeze(2)
        assert not torch.allclose(out.float(), wrong.float(), rtol=BF16_RTOL, atol=BF16_ATOL)
    except RuntimeError:
        pass  # shape/group contract rejection is also a detected mutation


@pytest.mark.skipif(not HIP, reason="requires ROCm GPU")
def test_C04_weight_cast_patch_bias_patch(monkeypatch):
    c = manual_cast.Conv3d(4, 6, (1, 3, 3), padding=(0, 1, 1), device="cuda", dtype=torch.float32)
    torch.nn.init.normal_(c.weight, std=0.1)
    torch.nn.init.normal_(c.bias, std=0.1)
    c.weight_function = [lambda w: w + 0.25]
    c.bias_function = [lambda b: b - 0.5]
    x = torch.randn(1, 4, 1, 7, 9, device="cuda", dtype=torch.bfloat16)
    cnt = Conv2DCounter(monkeypatch)
    out = c(x, autopad="causal_zero")
    assert cnt.n == 1, "C04 patched/cast fast path not hit"
    w = c.weight.to(torch.bfloat16) + 0.25
    b = c.bias.to(torch.bfloat16) - 0.5
    ref = F.conv3d(x, w, b, c.stride, c.padding, c.dilation, c.groups)
    torch.testing.assert_close(out, ref, rtol=BF16_RTOL, atol=BF16_ATOL)


@pytest.mark.skipif(not HIP, reason="requires ROCm GPU")
def test_C05_t_gt_1_uses_conv3d(monkeypatch):
    c = CausalConv3d(4, 6, 3, padding=1, device="cuda", dtype=torch.bfloat16)
    torch.nn.init.normal_(c.weight, std=0.1)
    torch.nn.init.normal_(c.bias, std=0.1)
    x = torch.randn(1, 4, 3, 8, 10, device="cuda", dtype=torch.bfloat16)
    cnt = Conv2DCounter(monkeypatch)
    out = c(x)
    assert cnt.n == 0, "C05 must not take conv2d path"
    # reference: causal pad 2 zeros then conv3d
    xp = torch.cat([torch.zeros(1, 4, 2, 8, 10, device="cuda", dtype=torch.bfloat16), x], 2)
    ref = F.conv3d(xp, c.weight, c.bias, (1, 1, 1), (0, 1, 1), (1, 1, 1), c.groups)
    torch.testing.assert_close(out, ref, rtol=BF16_RTOL, atol=BF16_ATOL)


@pytest.mark.skipif(not HIP, reason="requires ROCm GPU")
def test_C06_real_temporal_cache_preserved(monkeypatch):
    c = CausalConv3d(4, 6, 3, padding=1, device="cuda", dtype=torch.bfloat16)
    torch.nn.init.normal_(c.weight, std=0.1)
    torch.nn.init.normal_(c.bias, std=0.1)
    x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
    cnt = Conv2DCounter(monkeypatch)
    out = c(x, cache_x=cache)
    assert cnt.n == 0, "C06 real temporal cache must not take conv2d path"
    xp = torch.cat([torch.zeros(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16), cache, x], 2)
    ref = F.conv3d(xp, c.weight, c.bias, (1, 1, 1), (0, 1, 1), (1, 1, 1), c.groups)
    torch.testing.assert_close(out, ref, rtol=BF16_RTOL, atol=BF16_ATOL)


@pytest.mark.skipif(not HIP, reason="requires ROCm GPU")
def test_C07_bad_padding_conditions_fall_back(monkeypatch):
    c = disable_weight_init.Conv3d(
        4, 6, (1, 3, 3), padding=(1, 1, 1), device="cuda", dtype=torch.bfloat16
    )
    torch.nn.init.normal_(c.weight, std=0.1)
    x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
    cnt = Conv2DCounter(monkeypatch)
    out = c(x, autopad="causal_zero")
    assert cnt.n == 0, "C07 temporal padding must fall back"
    ref = F.conv3d(x, c.weight[:, :, -1:], c.bias, c.stride, c.padding, c.dilation, c.groups)
    torch.testing.assert_close(out, ref, rtol=BF16_RTOL, atol=BF16_ATOL)
    # padding_mode must be zeros
    c2 = disable_weight_init.Conv3d(
        4,
        6,
        (1, 3, 3),
        padding=(0, 1, 1),
        padding_mode="replicate",
        device="cuda",
        dtype=torch.bfloat16,
    )
    torch.nn.init.normal_(c2.weight, std=0.1)
    cnt.n = 0
    _ = c2(x, autopad="causal_zero")
    assert cnt.n == 0, "C07 padding_mode must fall back"


def test_C08_cpu_and_dtype_fallbacks(monkeypatch):
    # CPU path must never use the HIP specialization
    c = disable_weight_init.Conv3d(4, 6, (1, 3, 3), padding=(0, 1, 1))
    torch.nn.init.normal_(c.weight, std=0.1)
    x = torch.randn(1, 4, 1, 8, 10)
    cnt = Conv2DCounter(monkeypatch)
    out = c(x, autopad="causal_zero")
    assert cnt.n == 0, "C08 CPU must fall back"
    ref = F.conv3d(x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups)
    torch.testing.assert_close(out, ref, rtol=FP64_RTOL, atol=FP64_ATOL)
    if not HIP:
        pytest.skip("HIP dtype cases not runnable")
    # FP16/FP32 on HIP: B fast-paths, C must fall back (verified in ARM=C run)
    src = open(os.path.join(SRC, "comfy/ops.py")).read()
    strict = (
        "input.dtype == torch.bfloat16" in src and "not isinstance(weight, QuantizedTensor)" in src
    )
    for dt in (torch.float16, torch.float32):
        c = disable_weight_init.Conv3d(4, 6, (1, 3, 3), padding=(0, 1, 1), device="cuda", dtype=dt)
        torch.nn.init.normal_(c.weight, std=0.1)
        x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=dt)
        cnt.n = 0
        out = c(x, autopad="causal_zero")
        if strict:
            assert cnt.n == 0, f"C strict guard must not dispatch {dt} via conv2d"
        ref = F.conv3d(x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups)
        torch.testing.assert_close(out, ref, rtol=BF16_RTOL, atol=BF16_ATOL)
    # quantized weight: not constructible without a quant kernel here -> NOT_RUN
