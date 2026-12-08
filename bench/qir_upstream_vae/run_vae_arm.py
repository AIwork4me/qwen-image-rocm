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
p.add_argument("--src", required=True)
p.add_argument("--arm", required=True)
p.add_argument("--outdir", required=True)
p.add_argument("--latent", action="append", required=True, help="res:path")
p.add_argument("--warmups", type=int, default=1)
p.add_argument("--iters", type=int, default=5)
p.add_argument("--save-output", action="store_true")
p.add_argument("--profile", action="store_true")
p.add_argument("--device", default="0")
args = p.parse_args()
os.environ["HIP_VISIBLE_DEVICES"] = args.device
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, args.src)
import comfy.model_management
import comfy.sd
import comfy.utils
import torch

os.makedirs(args.outdir, exist_ok=True)


def find_sysfs_vram():
    pr = torch.cuda.get_device_properties(0)
    bdf = "%04x:%02x:%02x.%x" % (
        getattr(pr, "pci_domain_id", 0),
        pr.pci_bus_id,
        getattr(pr, "pci_device_id", 0),
        0,
    )
    import glob
    import re

    for d in sorted(glob.glob("/sys/class/drm/card*/device")):
        if not re.search(r"/card[0-9]+/device$", d):
            continue
        try:
            real = os.path.realpath(d)
            vp = os.path.join(d, "mem_info_vram_used")
            if bdf in real and os.path.exists(vp):
                return vp, bdf
        except Exception:
            pass
    return None, bdf


vram_path, bdf = find_sysfs_vram()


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


torch.cuda.init()
torch.cuda.synchronize()
vae_path = "/opt/work/models/vae/qwen_image_2.1_vae_bf16.safetensors"
sd = comfy.utils.load_torch_file(vae_path, safe_load=True)
t0 = time.perf_counter()
vae = comfy.sd.VAE(sd=sd, dtype=torch.bfloat16)
print("VAE constructed in %.3fs dtype=%s" % (time.perf_counter() - t0, vae.vae_dtype), flush=True)
params = list(vae.first_stage_model.parameters())
wdt = {}
for pp in params:
    wdt[str(pp.dtype)] = wdt.get(str(pp.dtype), 0) + 1
print("param dtypes", wdt, "nparams", sum(x.numel() for x in params), flush=True)

latents = [x.split(":", 1) for x in args.latent]
all_records = []
for res, path in latents:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    latent = blob["samples"] if isinstance(blob, dict) else blob
    print("latent", res, tuple(latent.shape), latent.dtype, flush=True)
    # first decode (cold within this process)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    sampler = VramSampler(vram_path) if vram_path else None
    if sampler:
        sampler.start()
    s = torch.cuda.Event(True)
    e = torch.cuda.Event(True)
    first_wall = time.perf_counter()
    s.record()
    with torch.inference_mode():
        out = vae.decode(latent)
    e.record()
    e.synchronize()
    first_wall = time.perf_counter() - first_wall
    first_ms = s.elapsed_time(e)
    if sampler:
        sampler.stop = True
        sampler.join()
    torch.cuda.synchronize()
    peak_alloc = torch.cuda.max_memory_allocated()
    peak_res = torch.cuda.max_memory_reserved()
    dev_peak = sampler.peak if sampler else 0
    print(
        f"first decode {res}: event={first_ms:.1f}ms wall={first_wall * 1000:.1f}ms "
        f"peak_alloc={peak_alloc / 1e9:.2f}GB devsampled={dev_peak / 1e9:.2f}GB",
        flush=True,
    )
    with torch.no_grad():
        for w in range(args.warmups):
            with torch.inference_mode():
                out = vae.decode(latent)
            torch.cuda.synchronize()
    times = []
    walls = []
    peaks = []
    devpeaks = []
    outs = []
    prof = None
    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            profile_memory=False,
        )
        prof.__enter__()
    for it in range(args.iters):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sampler = VramSampler(vram_path) if vram_path else None
        if sampler:
            sampler.start()
        s = torch.cuda.Event(True)
        e = torch.cuda.Event(True)
        t_wall = time.perf_counter()
        s.record()
        with torch.inference_mode():
            out = vae.decode(latent)
        e.record()
        e.synchronize()
        t_wall = time.perf_counter() - t_wall
        if sampler:
            sampler.stop = True
            sampler.join()
        ms = s.elapsed_time(e)
        times.append(ms)
        walls.append(t_wall * 1000)
        peaks.append(torch.cuda.max_memory_allocated())
        devpeaks.append(sampler.peak if sampler else 0)
        if args.save_output and it == args.iters - 1:
            cpu = out.detach().to("cpu", copy=True)
            outs.append(cpu)
            h = hashlib.sha256(cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            print(f"iter {it}: {ms:.1f}ms out_sha={h[:16]}", flush=True)
        else:
            print(f"iter {it}: {ms:.1f}ms", flush=True)
    if prof is not None:
        prof.__exit__(None, None, None)
        try:
            prof.export_chrome_trace(os.path.join(args.outdir, f"trace_{args.arm}_{res}.json.gz"))
        except Exception as ex:
            print("trace export failed", ex)
        try:
            ka = prof.key_averages()
            rows = []
            for ev in ka:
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
            json.dump(
                rows, open(os.path.join(args.outdir, f"prof_{args.arm}_{res}.json"), "w"), indent=1
            )
        except Exception as ex:
            print("prof summary failed", ex)
    rec = {
        "arm": args.arm,
        "res": res,
        "latent": path,
        "latent_sha256": hashlib.sha256(
            latent.contiguous().view(torch.uint8).numpy().tobytes()
        ).hexdigest(),
        "first_ms": first_ms,
        "first_wall_ms": first_wall * 1000,
        "times_ms": times,
        "walls_ms": walls,
        "p50_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "wall_p50_ms": statistics.median(walls),
        "peak_alloc": max(peaks),
        "peak_reserved": peak_res,
        "dev_sampled_peak": max(devpeaks),
        "out_sha256": hashlib.sha256(
            out.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes()
        ).hexdigest(),
        "out_shape": list(out.shape),
        "out_dtype": str(out.dtype),
        "device": torch.cuda.get_device_name(0),
        "bdf": bdf,
        "sysfs_vram": vram_path,
    }
    all_records.append(rec)
    if outs:
        torch.save(outs[0], os.path.join(args.outdir, f"out_{args.arm}_{res}.pt"))
    # free latent/out
    del out
    torch.cuda.empty_cache()
json.dump(all_records, open(os.path.join(args.outdir, f"arm_{args.arm}.json"), "w"), indent=1)
print("ARM_DONE", args.arm, flush=True)
