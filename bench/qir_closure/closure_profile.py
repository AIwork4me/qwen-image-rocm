# ruff: noqa: E402
import argparse
import json
import os
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.environ["HIP_VISIBLE_DEVICES"] = "0"
if a.mode == "on":
    os.environ["QIR12_ALLOW_UNQUALIFIED"] = "1"
    os.environ["QIR12_VAE_CONV2D"] = "1"
sys.path.insert(0, "/opt/work/closure/comfy")
sys.path.insert(0, "/opt/work/closure/repo/integrations/comfyui")
import comfy.sd
import comfy.utils

sd = comfy.utils.load_torch_file(
    "/opt/work/models/vae/qwen_image_2.1_vae_bf16.safetensors", safe_load=True
)
vae = comfy.sd.VAE(sd=sd, dtype=torch.bfloat16)
lat = torch.load(
    "/opt/work/qir12/latents/qsafe11_s42_2048.pt", map_location="cpu", weights_only=False
)["samples"]
with torch.inference_mode():
    vae.decode(lat)
torch.cuda.synchronize()
from torch.profiler import ProfilerActivity, profile

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=False,
    profile_memory=False,
) as prof:
    with torch.inference_mode():
        vae.decode(lat)
    torch.cuda.synchronize()
rows = []
for ev in prof.key_averages():
    if any(
        k in ev.key
        for k in [
            "slow_conv_dilated3d",
            "vol2col",
            "conv2d",
            "conv3d",
            "convolution",
            "im2col",
            "col2im",
        ]
    ):
        rows.append(
            {
                "key": ev.key,
                "count": ev.count,
                "self_cuda_ms": ev.self_device_time_total,
                "self_cpu_ms": ev.self_cpu_time_total,
            }
        )
rows.sort(key=lambda x: -x["self_cuda_ms"])
json.dump(rows, open(a.out, "w"), indent=1)
import os

os.makedirs("/opt/work/qir_upstream/results/f02_profile", exist_ok=True)
prof.export_chrome_trace(f"/opt/work/qir_upstream/results/f02_profile/trace_{a.mode}.json.gz")
print(a.mode, [(r["key"], r["count"]) for r in rows[:6]])
