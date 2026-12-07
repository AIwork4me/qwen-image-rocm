# ruff: noqa: E402
import json
import os
import sys

import torch

os.environ["HIP_VISIBLE_DEVICES"] = "0"
os.environ["QIR12_ALLOW_UNQUALIFIED"] = "1"
os.environ["QIR12_VAE_CONV2D"] = "1"
sys.path.insert(0, "/opt/work/closure/comfy")
sys.path.insert(0, "/opt/work/closure/repo/integrations/comfyui")
import torch.nn.functional as F
from comfy.ldm.wan.vae import CausalConv3d
from comfy.ops import disable_weight_init

rows = []


def ref_causal(conv, x, w=None):
    if w is None:
        w = conv.weight
    b = conv.bias
    with torch.no_grad():
        if x.shape[2] == 1:
            return F.conv3d(
                x, w[:, :, -1:], b, conv.stride, conv.padding, conv.dilation, conv.groups
            )
        xp = x
        if getattr(conv, "_padding", 0) > 0:
            pad = torch.zeros(
                x.shape[0],
                x.shape[1],
                conv._padding,
                x.shape[3],
                x.shape[4],
                device=x.device,
                dtype=x.dtype,
            )
            xp = torch.cat([pad, x], 2)
        return F.conv3d(xp, w, b, conv.stride, conv.padding, conv.dilation, conv.groups)


def run_case(name, conv, x, expect_fast, ref=None, grad=False, cache_kw=None):
    calls = {"c2": 0, "c3": 0}
    o2, o3 = F.conv2d, F.conv3d

    def w2(*a, **k):
        calls["c2"] += 1
        return o2(*a, **k)

    def w3(*a, **k):
        calls["c3"] += 1
        return o3(*a, **k)

    F.conv2d, F.conv3d = w2, w3
    try:
        if grad:
            out = conv(x)
        else:
            with torch.inference_mode():
                out = conv(x, **(cache_kw or {}))
    finally:
        F.conv2d, F.conv3d = o2, o3
    hit = calls["c2"] > 0
    close = None
    if ref is not None:
        with torch.no_grad():
            try:
                close = bool(torch.allclose(out.float(), ref.float(), rtol=2e-2, atol=2e-2))
            except Exception as e:
                close = "ERR:" + str(e)[:60]
    ok = (hit == expect_fast) and (close is not False)
    rows.append(
        {
            "case": name,
            "fast_path_hit": hit,
            "expected_fast": expect_fast,
            "pass": bool(ok),
            "numeric_close": close,
            "conv2d_calls": calls["c2"],
            "conv3d_calls": calls["c3"],
        }
    )
    print(rows[-1], flush=True)


def causal(in_ch=4, out_ch=6, kt=1, **kw):
    c = CausalConv3d(
        in_ch, out_ch, kt, padding=(0, 1, 1), device="cuda", dtype=torch.bfloat16, **kw
    )
    with torch.no_grad():
        torch.nn.init.normal_(c.weight, std=0.1)
        if c.bias is not None:
            torch.nn.init.normal_(c.bias, std=0.1)
    c.eval()
    return c


# eligible
c = causal()
x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
run_case("T1_kt1_bf16_plain", c, x, True, ref_causal(c, x))
c = causal(bias=False)
x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
run_case("no_bias", c, x, True, ref_causal(c, x))
# stride/dilation/groups eligible
c = CausalConv3d(
    4,
    6,
    1,
    stride=(1, 2, 1),
    padding=(0, 2, 1),
    dilation=(1, 2, 1),
    groups=2,
    device="cuda",
    dtype=torch.bfloat16,
)
with torch.no_grad():
    torch.nn.init.normal_(c.weight, std=0.1)
    torch.nn.init.normal_(c.bias, std=0.1)
c.eval()
x = torch.randn(1, 4, 1, 11, 13, device="cuda", dtype=torch.bfloat16)
run_case("stride_dilation_groups", c, x, True, ref_causal(c, x))
# non-contiguous
c = causal()
x = torch.randn(1, 8, 10, 4, device="cuda", dtype=torch.bfloat16).permute(0, 3, 2, 1).unsqueeze(2)
run_case("non_contiguous", c, x, True, ref_causal(c, x))
# T>1 (causal temporal padding retained -> fallback)
c = CausalConv3d(4, 6, 3, padding=1, device="cuda", dtype=torch.bfloat16)
c.eval()
with torch.no_grad():
    torch.nn.init.normal_(c.weight, std=0.1)
    torch.nn.init.normal_(c.bias, std=0.1)
    x = torch.randn(1, 4, 3, 8, 10, device="cuda", dtype=torch.bfloat16)
    run_case("T3_kt3", c, x, False, ref_causal(c, x))
# T=1 kt=3 fallback (upstream autopad slices last tap)
c = CausalConv3d(4, 6, 3, padding=1, device="cuda", dtype=torch.bfloat16)
c.eval()
with torch.no_grad():
    torch.nn.init.normal_(c.weight, std=0.1)
    torch.nn.init.normal_(c.bias, std=0.1)
    x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
    run_case("T1_kt3", c, x, False, ref_causal(c, x))
# cache_x fallback
c = CausalConv3d(4, 6, 3, padding=1, device="cuda", dtype=torch.bfloat16)
c.eval()
with torch.no_grad():
    torch.nn.init.normal_(c.weight, std=0.1)
    torch.nn.init.normal_(c.bias, std=0.1)
    x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
xp = torch.cat([torch.zeros(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16), cache, x], 2)
run_case(
    "cache_x",
    c,
    x,
    False,
    ref=F.conv3d(xp, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups),
    cache_kw={"cache_x": cache},
)
# cache_list fallback
c = causal()
x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
cl = [x.clone()]
run_case("cache_list", c, x, False, None, cache_kw={"cache_list": cl, "cache_idx": 0})
# fp16/fp32 fallback
for dt in (torch.float16, torch.float32):
    c = causal().to(dt)
    x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=dt)
    run_case("dtype_" + str(dt).replace("torch.", ""), c, x, False, ref_causal(c, x))
# weight function / cast_weights fallback
c = causal()
c.weight_function = [lambda w: w + 0.1]
x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
run_case("weight_function", c, x, False, ref_causal(c, x, w=c.weight + 0.1))
c = causal()
c.comfy_cast_weights = True
x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
run_case("comfy_cast_weights", c, x, False, ref_causal(c, x))
# CPU fallback
c = disable_weight_init.Conv3d(4, 6, (1, 3, 3), padding=(0, 1, 1))
c.eval()
x = torch.randn(1, 4, 1, 8, 10)
with torch.no_grad():
    run_case(
        "cpu",
        c,
        x,
        False,
        F.conv3d(x, c.weight[:, :, -1:], c.bias, c.stride, c.padding, c.dilation, c.groups),
    )
# training fallback
c = causal()
c.train()
x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
run_case("training", c, x, False, ref_causal(c, x))
# grad enabled fallback
c = causal()
x = torch.randn(1, 4, 1, 8, 10, device="cuda", dtype=torch.bfloat16)
run_case("grad_enabled", c, x, False, ref_causal(c, x), grad=True)
json.dump(rows, open("/opt/work/qir_upstream/results/f01_fallback.json", "w"), indent=1)
print("SUMMARY", sum(1 for r in rows if r["pass"]), "/", len(rows))
