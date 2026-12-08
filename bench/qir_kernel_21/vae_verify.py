"""Direct VAE (Wan singleton) numerical/latency verification.

Runs one mode per process (stock Conv3D or guarded Conv2D) on the same latent
so the class-level patch cannot leak between arms.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "delivery" / "qir-kernel-2.1"
COMFY = Path(os.environ.get("QIR21_COMFY_DIR", "/work/qir21/ComfyUI"))
VAE_PATH = Path("/opt/work/models/vae/qwen_image_2.1_vae_bf16.safetensors")


def sha(t) -> str:
    return hashlib.sha256(
        t.detach().contiguous().view(__import__("torch").uint8).cpu().numpy().tobytes()
    ).hexdigest()


class VramSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_evt = threading.Event()
        self.peak = None
        self.path = None
        try:
            lib = ctypes.CDLL("libamdhip64.so")
            q = lib.hipDeviceGetPCIBusId
            q.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
            q.restype = ctypes.c_int
            buf = ctypes.create_string_buffer(64)
            if q(buf, len(buf), 0) == 0:
                bdf = buf.value.decode("ascii").lower()
                for d in sorted(Path("/sys/class/drm").glob("card*/device")):
                    if "card" not in d.name:
                        continue
                    real = os.path.realpath(d)
                    if bdf in real and (d / "mem_info_vram_used").exists():
                        self.path = d / "mem_info_vram_used"
                        break
        except Exception:  # noqa: BLE001
            pass

    def run(self):
        if self.path is None:
            return
        while not self.stop_evt.is_set():
            try:
                v = int(self.path.read_text().strip())
                self.peak = v if self.peak is None else max(self.peak, v)
            except Exception:  # noqa: BLE001
                pass
            self.stop_evt.wait(0.02)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stock", "conv2d"], required=True)
    ap.add_argument("--latent", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--receipt", default="")
    args = ap.parse_args()
    os.environ["QIR21_VAE_RECEIPT"] = args.receipt
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if str(COMFY) not in sys.path:
        sys.path.insert(0, str(COMFY))
    if str(PKG) not in sys.path:
        sys.path.insert(0, str(PKG))

    import comfy.sd
    import comfy.utils
    import torch
    from src import vae_dispatch

    if args.mode == "conv2d":
        st = vae_dispatch.enable_vae_conv2d("on")
        if not st.enabled:
            print(json.dumps({"mode": args.mode, "error": st.reason_code, "reason": st.reason}))
            return 3
    else:
        st = vae_dispatch.status()

    blob = torch.load(args.latent, map_location="cpu", weights_only=False)
    latent = (blob["samples"] if isinstance(blob, dict) else blob).to("cuda", torch.bfloat16)
    sd = comfy.utils.load_torch_file(str(VAE_PATH), safe_load=True)
    vae = comfy.sd.VAE(sd=sd, dtype=torch.bfloat16, device=torch.device("cuda"))
    fsm = vae.first_stage_model
    dec = getattr(fsm, "decoder", None)
    stages = []
    if dec is not None:
        if getattr(dec, "middle", None) is not None:
            stages.append(dec.middle)
        ups = getattr(dec, "upsamples", None)
        if ups is not None:
            stages.extend(list(ups.children()))
    stage_hashes: dict[str, str] = {}
    handles = []

    def make_hook(idx):
        def hook(_m, _i, o):
            try:
                stage_hashes[f"stage_{idx:02d}"] = sha(o)
            except Exception:  # noqa: BLE001
                pass

        return hook

    for i, m in enumerate(stages):
        handles.append(m.register_forward_hook(make_hook(i)))

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(args.warmup):
            vae.decode(latent)
    torch.cuda.synchronize()
    stage_hashes.clear()
    torch.cuda.reset_peak_memory_stats()
    times = []
    walls = []
    peaks = []
    sampler = VramSampler()
    sampler.start()
    outs = []
    for _ in range(args.iters):
        torch.cuda.synchronize()
        s = torch.cuda.Event(True)
        e = torch.cuda.Event(True)
        t0 = time.perf_counter()
        s.record()
        with torch.inference_mode():
            image = vae.decode(latent)
        e.record()
        e.synchronize()
        walls.append(time.perf_counter() - t0)
        times.append(s.elapsed_time(e))
        peaks.append(torch.cuda.max_memory_allocated())
        outs.append(image)
    sampler.stop_evt.set()
    sampler.join(timeout=2)
    final = outs[-1]
    raw = final.detach().contiguous().view(torch.uint8).cpu().numpy()
    rec = {
        "mode": args.mode,
        "latent": str(args.latent),
        "latent_shape": list(latent.shape),
        "latent_dtype": str(latent.dtype),
        "latent_sha256": sha(latent),
        "decode_event_ms": times,
        "decode_wall_ms": [round(x * 1000, 3) for x in walls],
        "decode_median_ms": sorted(times)[len(times) // 2],
        "decode_wall_median_ms": round(sorted(walls)[len(walls) // 2] * 1000, 3),
        "peak_alloc_bytes": int(max(peaks)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "vram_sampled_peak_bytes": sampler.peak,
        "vram_measurement": "SAMPLED_OBSERVED_PEAK_20MS" if sampler.peak else "NOT_ESTABLISHED",
        "output_shape": list(final.shape),
        "output_dtype": str(final.dtype),
        "output_float_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "output_uint8_sha256": sha((final.clamp(0, 1) * 255).round().to(torch.uint8)),
        "output_min": float(final.min()),
        "output_max": float(final.max()),
        "output_finite": bool(torch.isfinite(final).all()),
        "stage_count": len(stages),
        "stage_hashes": dict(sorted(stage_hashes.items())),
        "vae_dispatch": vae_dispatch.status().to_dict(),
        "env": {
            "QIR21_VAE_CONV2D": os.environ.get("QIR21_VAE_CONV2D"),
            "QIR21_ALLOW_UNQUALIFIED": os.environ.get("QIR21_ALLOW_UNQUALIFIED"),
        },
    }
    for h in handles:
        h.remove()
    out.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(
            {k: rec[k] for k in ("mode", "decode_median_ms", "output_float_sha256", "stage_count")}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
