# ruff: noqa: E402
import argparse
import hashlib
import json
import os
import statistics
import sys
import threading
import time

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["on", "off"], required=True)
p.add_argument("--latent", required=True)
p.add_argument("--tag", required=True)
p.add_argument("--outdir", required=True)
p.add_argument("--iters", type=int, default=30)
p.add_argument("--warmups", type=int, default=10)
p.add_argument("--device", default="0")
a = p.parse_args()
os.environ["HIP_VISIBLE_DEVICES"] = a.device
if a.mode == "on":
    os.environ["QIR12_ALLOW_UNQUALIFIED"] = "1"
    os.environ["QIR12_VAE_CONV2D"] = "1"
else:
    os.environ.pop("QIR12_VAE_CONV2D", None)
    os.environ.pop("QIR12_ALLOW_UNQUALIFIED", None)
sys.path.insert(0, "/opt/work/closure/comfy")
sys.path.insert(0, "/opt/work/closure/repo/integrations/comfyui")
import comfy.sd
import comfy.utils
import qir12_lab
import torch

os.makedirs(a.outdir, exist_ok=True)


def sha_t(t):
    return hashlib.sha256(
        t.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


class Sampler(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.path = path
        self.peak = 0
        self.stop = False
        self.n = 0

    def run(self):
        while not self.stop:
            try:
                self.peak = max(self.peak, int(open(self.path).read().strip()))
                self.n += 1
            except Exception:
                pass
            time.sleep(0.02)


bdf, counter = qir12_lab._resolve_vram_sys(torch.device("cuda"))
sd = comfy.utils.load_torch_file(
    "/opt/work/models/vae/qwen_image_2.1_vae_bf16.safetensors", safe_load=True
)
vae = comfy.sd.VAE(sd=sd, dtype=torch.bfloat16)
lat = torch.load(a.latent, map_location="cpu", weights_only=False)
lat = lat["samples"] if isinstance(lat, dict) else lat


def run():
    with torch.inference_mode():
        return vae.decode(lat)


for _ in range(a.warmups):
    run()
    torch.cuda.synchronize()
times = []
walls = []
peaks = []
devpeaks = []
first = None
for it in range(a.iters):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    sam = Sampler(counter) if counter else None
    if sam:
        sam.start()
    s = torch.cuda.Event(True)
    e = torch.cuda.Event(True)
    t0 = time.perf_counter()
    s.record()
    out = run()
    e.record()
    e.synchronize()
    w = time.perf_counter() - t0
    if sam:
        sam.stop = True
        sam.join()
    times.append(s.elapsed_time(e))
    walls.append(w * 1000)
    peaks.append(torch.cuda.max_memory_allocated())
    devpeaks.append(sam.peak if sam else 0)
    if it == 0:
        first = times[0]
    print(it, round(times[-1], 2), flush=True)
rec = {
    "mode": a.mode,
    "tag": a.tag,
    "latent": a.latent,
    "latent_sha256": sha_t(lat),
    "iters": a.iters,
    "warmups": a.warmups,
    "times_ms": times,
    "walls_ms": walls,
    "p50_ms": statistics.median(times),
    "mean_ms": statistics.mean(times),
    "min_ms": min(times),
    "max_ms": max(times),
    "p95_ms": sorted(times)[int(0.95 * len(times)) - 1],
    "wall_p50": statistics.median(walls),
    "peak_alloc": max(peaks),
    "peak_reserved": torch.cuda.max_memory_reserved(),
    "dev_sampled_peak": max(devpeaks + [0]),
    "out_sha256": sha_t(out),
    "out_shape": list(out.shape),
    "bdf": bdf,
    "counter": counter,
}
json.dump(rec, open(os.path.join(a.outdir, f"{a.tag}_{a.mode}.json"), "w"), indent=1)
print("DONE", a.tag, a.mode, round(rec["p50_ms"], 1), flush=True)
