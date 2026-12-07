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
p.add_argument("--iters", type=int, default=5)
p.add_argument("--warmups", type=int, default=1)
p.add_argument("--save-output", action="store_true")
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
    if t is None:
        return None
    return hashlib.sha256(
        t.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


class VramSampler(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.path = path
        self.peak = 0
        self.stop = False
        self.n = 0

    def run(self):
        while not self.stop:
            try:
                v = int(open(self.path).read().strip())
                self.peak = max(self.peak, v)
                self.n += 1
            except Exception:
                pass
            time.sleep(0.02)


bdf, counter = qir12_lab._resolve_vram_sys(torch.device("cuda"))
print("BDF", bdf, "counter", counter, flush=True)
sd = comfy.utils.load_torch_file(
    "/opt/work/models/vae/qwen_image_2.1_vae_bf16.safetensors", safe_load=True
)
vae = comfy.sd.VAE(sd=sd, dtype=torch.bfloat16)
decoder = vae.first_stage_model.decoder
stage_stats = {}


def mk(name):
    def hook(mod, inp, out):
        if isinstance(out, tuple):
            out = out[0]
        if out is None:
            return
        rec = stage_stats.setdefault(name, {"calls": 0, "sha": [], "shape": []})
        rec["calls"] += 1
        rec["sha"].append(sha_t(out))
        rec["shape"].append(list(out.shape))

    return hook


hook_names = [
    "conv1",
    "middle.0",
    "middle.1",
    "middle.2",
    "upsamples.0",
    "upsamples.1",
    "upsamples.2",
    "upsamples.3",
    "upsamples.4",
    "head",
]
mods = dict(decoder.named_modules())
for n in hook_names:
    if n in mods:
        mods[n].register_forward_hook(mk(n))
# guard diagnostics
guard_stats = {"calls": 0, "eligible": 0, "rejected": 0, "reasons": {}}
orig_guard = qir12_lab.singleton_conv2d_eligible


def diag(conv, x, cache_x, cache_list, cache_idx, torch_mod):
    r = orig_guard(conv, x, cache_x, cache_list, cache_idx, torch_mod)
    guard_stats["calls"] += 1
    if r:
        guard_stats["eligible"] += 1
    else:
        guard_stats["rejected"] += 1
        reasons = []
        w = getattr(conv, "weight", None)
        pr = getattr(conv, "padding", None)
        if cache_x is not None:
            reasons.append("cache_x")
        if cache_list is not None:
            reasons.append("cache_list")
        if cache_idx is not None:
            reasons.append("cache_idx")
        if torch_mod.version.hip is None:
            reasons.append("not_hip")
        if torch_mod.is_grad_enabled():
            reasons.append("grad")
        if getattr(conv, "training", True):
            reasons.append("training")
        if getattr(conv, "comfy_cast_weights", True):
            reasons.append("cast_weights")
        if getattr(conv, "weight_function", None):
            reasons.append("weight_function")
        if getattr(conv, "bias_function", None):
            reasons.append("bias_function")
        if getattr(x.device, "type", None) != "cuda":
            reasons.append("device")
        if w is None or type(w) not in (torch_mod.Tensor, torch_mod.nn.Parameter):
            reasons.append("weight_type")
        if getattr(x, "ndim", 0) != 5 or getattr(w, "ndim", 0) != 5:
            reasons.append("ndim")
        if getattr(x, "shape", [0] * 5)[2] != 1:
            reasons.append("T")
        if w is not None and getattr(w, "shape", [0] * 5)[2] != 1:
            reasons.append("kt")
        if w is not None and (x.dtype != w.dtype or x.dtype != torch_mod.bfloat16):
            reasons.append("dtype")
        if getattr(conv, "_padding", None) != 0:
            reasons.append("_padding")
        if not (isinstance(pr, tuple) and len(pr) == 3 and pr[0] == 0):
            reasons.append("padding")
        if getattr(conv, "padding_mode", None) != "zeros":
            reasons.append("padding_mode")
        key = ",".join(reasons) or "unknown"
        guard_stats["reasons"][key] = guard_stats["reasons"].get(key, 0) + 1
    return r


if a.mode == "on":
    qir12_lab.singleton_conv2d_eligible = diag

lat = torch.load(a.latent, map_location="cpu", weights_only=False)
lat = lat["samples"] if isinstance(lat, dict) else lat
print("latent", tuple(lat.shape), lat.dtype, flush=True)


def run():
    with torch.inference_mode():
        return vae.decode(lat)


torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
s = torch.cuda.Event(True)
e = torch.cuda.Event(True)
sam = VramSampler(counter) if counter else None
if sam:
    sam.start()
t0 = time.perf_counter()
s.record()
out = run()
e.record()
e.synchronize()
first_wall = time.perf_counter() - t0
if sam:
    sam.stop = True
    sam.join()
first_ms = s.elapsed_time(e)
first_peak_alloc = torch.cuda.max_memory_allocated()
first_peak_res = torch.cuda.max_memory_reserved()
print(
    f"first {first_ms:.1f}ms wall {first_wall * 1000:.1f}ms "
    f"alloc {first_peak_alloc / 1e9:.2f}GB dev {sam.peak / 1e9 if sam else 0:.2f}GB",
    flush=True,
)
for _ in range(a.warmups):
    run()
    torch.cuda.synchronize()
times = []
peaks = []
devpeaks = []
walls = []
for it in range(a.iters):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    sam = VramSampler(counter) if counter else None
    if sam:
        sam.start()
    s = torch.cuda.Event(True)
    e = torch.cuda.Event(True)
    t0 = time.perf_counter()
    s.record()
    out = run()
    e.record()
    e.synchronize()
    wall = time.perf_counter() - t0
    if sam:
        sam.stop = True
        sam.join()
    times.append(s.elapsed_time(e))
    walls.append(wall * 1000)
    peaks.append(torch.cuda.max_memory_allocated())
    devpeaks.append(sam.peak if sam else 0)
    print(f"iter {it}: {times[-1]:.1f}ms", flush=True)
rec = {
    "mode": a.mode,
    "latent": a.latent,
    "latent_sha256": sha_t(lat),
    "tag": a.tag,
    "first_ms": first_ms,
    "first_wall_ms": first_wall * 1000,
    "times_ms": times,
    "walls_ms": walls,
    "p50_ms": statistics.median(times),
    "min_ms": min(times),
    "max_ms": max(times),
    "first_peak_alloc": first_peak_alloc,
    "first_peak_reserved": first_peak_res,
    "first_dev_sampled": sam.peak if sam else 0,
    "peak_alloc": max(peaks),
    "peak_reserved": max([first_peak_res] + [0]),
    "dev_sampled_peak": max(devpeaks + [first_peak_alloc * 0]),
    "out_sha256": sha_t(out),
    "out_shape": list(out.shape),
    "out_dtype": str(out.dtype),
    "guard_stats": guard_stats,
    "stages": stage_stats,
    "bdf": bdf,
    "counter": counter,
}
json.dump(rec, open(os.path.join(a.outdir, f"{a.tag}_{a.mode}.json"), "w"), indent=1)
if a.save_output:
    torch.save(out.detach().to("cpu"), os.path.join(a.outdir, f"out_{a.tag}_{a.mode}.pt"))
print("DONE", a.tag, a.mode, rec["p50_ms"], guard_stats, flush=True)
