import hashlib
import json
import os
import sys
import time
import uuid

import numpy as np
import requests
import torch
from PIL import Image

port = 8199
res = sys.argv[1]
arm = sys.argv[2] if len(sys.argv) > 2 else "B"
base = f"http://127.0.0.1:{port}"
vae_info = requests.get(base + "/object_info/VAELoader").json()
vaes = vae_info["VAELoader"]["input"]["required"]["vae_name"][0]
lat_info = requests.get(base + "/object_info/LoadLatent").json()
lats = lat_info["LoadLatent"]["input"]["required"]["latent"][0]
print("vaes", vaes, "latents", lats)
wf = {
    "1": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
    "2": {"class_type": "LoadLatent", "inputs": {"latent": f"qsafe_{res}.latent"}},
    "3": {"class_type": "VAEDecode", "inputs": {"samples": ["2", 0], "vae": ["1", 0]}},
    "4": {
        "class_type": "SaveImage",
        "inputs": {"images": ["3", 0], "filename_prefix": f"native_{arm}_{res}"},
    },
}
t0 = time.perf_counter()
r = requests.post(base + "/prompt", json={"prompt": wf, "client_id": str(uuid.uuid4())})
print("submit", r.status_code, r.text[:200])
pid = r.json()["prompt_id"]
for i in range(600):
    h = requests.get(base + f"/history/{pid}").json()
    if pid in h:
        break
    time.sleep(0.5)
dt = time.perf_counter() - t0
print("native wall", round(dt, 3))
h = h[pid]
print("status", h.get("status"))
imgs = h["outputs"]["4"]["images"]
print("images", imgs)
img = imgs[0]
fn = os.path.join(img.get("subfolder", ""), img["filename"])
url = (
    base
    + "/view?filename="
    + requests.utils.quote(img["filename"])
    + "&subfolder="
    + requests.utils.quote(img.get("subfolder", ""))
    + "&type="
    + img.get("type", "output")
)
p = requests.get(url)
open(f"/opt/work/qir_upstream/native_out/native_{arm}_{res}.png", "wb").write(p.content)
arr = np.array(
    Image.open(f"/opt/work/qir_upstream/native_out/native_{arm}_{res}.png").convert("RGBA")
)
# expected from harness
t = torch.load(
    f"/opt/work/qir_upstream/results/pass1/out_{arm}_{res}.pt",
    map_location="cpu",
    weights_only=False,
)
if t.ndim == 5:
    t = t.reshape(-1, t.shape[-3], t.shape[-2], t.shape[-1])
t = t[0] if t.ndim == 4 else t
exp = np.clip(255.0 * t.numpy(), 0, 255).astype(np.uint8)
eq = bool(np.array_equal(arr, exp))
print("native_pixel_exact_vs_harness", eq, "shape", arr.shape, exp.shape)
if not eq:
    print("maxdiff", np.abs(arr.astype(np.int16) - exp.astype(np.int16)).max())
rec = {
    "arm": arm,
    "res": int(res),
    "native_wall_s": dt,
    "status": h.get("status", {}),
    "pixel_exact_vs_harness": eq,
    "png_sha256": hashlib.sha256(
        open(f"/opt/work/qir_upstream/native_out/native_{arm}_{res}.png", "rb").read()
    ).hexdigest(),
    "pixel_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
    "expected_pixel_sha256": hashlib.sha256(exp.tobytes()).hexdigest(),
}
json.dump(rec, open(f"/opt/work/qir_upstream/native_out/native_{arm}_{res}.json", "w"), indent=1)
print(json.dumps(rec, indent=1))
