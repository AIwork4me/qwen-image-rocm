import json

import torch
import torch.nn.functional as F
from safetensors import safe_open

f = safe_open("/opt/work/models/vae/qwen_image_2.1_vae_bf16.safetensors", framework="pt")
cases = [
    ("decoder.conv1", (1152, 64, 1, 3, 3), 128, 1, 1, 1),
    ("decoder.middle.0.residual.2", (1152, 1152, 1, 3, 3), 128, 1, 1, 1),
    ("decoder.head.2", (4, 144, 1, 3, 3), 2048, 1, 1, 1),
]
rows = []
torch.manual_seed(1234)
for name, wshape, sp, pad, dil, stride in cases:
    w = f.get_tensor(name + ".weight").to(torch.bfloat16).cuda()
    b = f.get_tensor(name + ".bias").to(torch.bfloat16).cuda()
    x = torch.randn(1, wshape[1], 1, sp, sp, device="cuda", dtype=torch.bfloat16)
    o3 = F.conv3d(x, w, b, (1, stride, stride), (0, pad, pad), (1, dil, dil), 1)
    o2 = F.conv2d(
        x.squeeze(2), w.squeeze(2), b, (stride, stride), (pad, pad), (dil, dil), 1
    ).unsqueeze(2)
    d = (o2.float() - o3.float()).abs()
    rel = (
        torch.linalg.vector_norm(o2.float() - o3.float())
        / torch.linalg.vector_norm(o3.float()).clamp_min(1e-30)
    ).item()
    row = dict(
        case=name,
        shape=str(wshape),
        spatial=sp,
        full_gpu_equal=bool(torch.equal(o2, o3)),
        full_gpu_max_abs=float(d.max()),
        full_gpu_mean_abs=float(d.mean()),
        full_gpu_rel_l2=rel,
        full_nan=int(torch.isnan(o2).sum()),
        full_inf=int(torch.isinf(o2).sum()),
    )
    # FP64 CPU reference on a small spatial crop with the same real weights
    sc = 16
    xc = x[:, :, :, :sc, :sc].double().cpu()
    wc = w.double().cpu()
    bc = b.double().cpu()
    r64 = F.conv3d(xc, wc, bc, (1, stride, stride), (0, pad, pad), (1, dil, dil), 1)
    o2c = F.conv2d(
        x[:, :, :, :sc, :sc].squeeze(2).double().cpu(),
        wc.squeeze(2),
        bc,
        (stride, stride),
        (pad, pad),
        (dil, dil),
        1,
    ).unsqueeze(2)
    dc = (o2c - r64).abs()
    relc = (
        torch.linalg.vector_norm(o2c - r64) / torch.linalg.vector_norm(r64).clamp_min(1e-30)
    ).item()
    row.update(
        fp64_ref_max_abs=float(dc.max()),
        fp64_ref_mean_abs=float(dc.mean()),
        fp64_ref_rel_l2=relc,
        fp64_ref_equal=bool(torch.equal(o2c, r64)),
    )
    o2s = F.conv2d(
        x[:, :, :, :sc, :sc].squeeze(2),
        w.squeeze(2),
        b,
        (stride, stride),
        (pad, pad),
        (dil, dil),
        1,
    ).unsqueeze(2)
    ds = (o2s.double().cpu() - r64).abs()
    rels = (
        torch.linalg.vector_norm(o2s.double().cpu() - r64)
        / torch.linalg.vector_norm(r64).clamp_min(1e-30)
    ).item()
    row.update(
        gpu_bf16_vs_fp64_max_abs=float(ds.max()),
        gpu_bf16_vs_fp64_mean_abs=float(ds.mean()),
        gpu_bf16_vs_fp64_rel_l2=rels,
    )
    try:
        torch.testing.assert_close(o2, o3, rtol=2e-2, atol=2e-2)
        row["assert_close_bf16"] = True
    except Exception as e:
        row["assert_close_bf16"] = False
        row["assert_close_err"] = str(e)[:200]
    rows.append(row)
    print(row)
json.dump(
    rows, open("/opt/work/qir_upstream/results/real_weight_operator_numerics.json", "w"), indent=1
)
