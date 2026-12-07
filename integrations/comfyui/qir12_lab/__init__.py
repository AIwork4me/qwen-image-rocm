"""QIR-KERNEL-1.2 research instrumentation (opt-in, inert by default).

Environment gates (all optional):
  QIR12_LAB_DIR    directory for JSON records (default /tmp/qir12_lab)
  QIR12_VRAM_SYS   sysfs path for instantaneous device VRAM
                   (default /sys/class/drm/card1/device/mem_info_vram_used)
  QIR12_ATTN_DIR   when set, records every attention call (shape/dtype/path,
                   CUDA-event GPU time) per DiT forward into attention.jsonl

Nodes:
  QIRLatentSave    save LATENT to a .pt for frozen-latent experiments
  QIRLatentLoad    load a frozen LATENT
  QIRVAEDecode     production VAEDecode with residency control (keep|exclusive),
                   optional tiling, CUDA-event timing, sysfs VRAM peak,
                   optional torch profiler op table

This custom node changes nothing unless one of its nodes is placed in a
workflow or QIR12_ATTN_DIR is set. It is research code, not a production path.
"""

import gc
import hashlib
import json
import os
import subprocess
import threading
import time

import torch

LAB_DIR = os.environ.get("QIR12_LAB_DIR", "/tmp/qir12_lab")
ATTN_DIR = os.environ.get("QIR12_ATTN_DIR", "")


def _resolve_vram_sys():
    """sysfs VRAM counter for the ROCm device (not sysfs card index 0/1).

    rocm-smi's cardN numbering is the KFD order and does not match
    /sys/class/drm/cardN; resolve through the PCI BDF it reports.
    """
    override = os.environ.get("QIR12_VRAM_SYS", "")
    if override:
        return override
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showbus", "--csv", "--loglevel", "error"],
            text=True,
            timeout=10,
        )
        for line in out.splitlines():
            parts = line.strip().split(",")
            if len(parts) >= 2 and parts[1].count(":") == 2:
                bdf = parts[1].strip()
                path = f"/sys/bus/pci/devices/{bdf}/mem_info_vram_used"
                if os.path.exists(path):
                    return path
    except Exception:  # noqa: BLE001
        pass
    for card in ("card2", "card1", "card0"):
        path = f"/sys/class/drm/{card}/device/mem_info_vram_used"
        if os.path.exists(path):
            return path
    return "/sys/class/drm/card0/device/mem_info_vram_used"


VRAM_SYS = _resolve_vram_sys()


def _log(msg):
    print(f"[qir12_lab] {msg}", flush=True)


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def _read_vram():
    try:
        with open(VRAM_SYS) as f:
            return int(f.read().strip())
    except Exception:  # noqa: BLE001
        return None


class VramSampler(threading.Thread):
    """Samples instantaneous device VRAM from sysfs at a fixed interval."""

    def __init__(self, interval=0.02):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_evt = threading.Event()
        self.peak = 0
        self.samples = []
        self.t0 = None

    def run(self):
        self.t0 = time.perf_counter()
        while not self.stop_evt.is_set():
            v = _read_vram()
            if v is not None:
                self.samples.append((round(time.perf_counter() - self.t0, 4), v))
                if v > self.peak:
                    self.peak = v
            self.stop_evt.wait(self.interval)

    def stop(self):
        self.stop_evt.set()
        self.join(timeout=2)


def _event_time(fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    out = fn()
    end.record()
    torch.cuda.synchronize()
    return out, start.elapsed_time(end)


def _sha_tensor(t):
    if t is None:
        return None
    if t.dtype == torch.bfloat16:
        t = t.float()
    a = t.detach().to("cpu").contiguous().numpy()
    return hashlib.sha256(a.tobytes()).hexdigest()


def _to_uint8_image(images):
    """ComfyUI IMAGE tensor is [B,H,W,C] float in [0,1]."""
    return (images.clamp(0, 1) * 255.0).round().to(torch.uint8)


class QIRLatentSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "path": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "save"
    CATEGORY = "qir_kernel"
    OUTPUT_NODE = True

    def save(self, samples, path):
        latent = samples["samples"]
        cpu = latent.detach().to("cpu", copy=True)
        torch.save({"samples": cpu}, path)
        _log(f"saved latent {tuple(cpu.shape)} {cpu.dtype} -> {path}")
        return (samples,)


class QIRLatentLoad:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"path": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"
    CATEGORY = "qir_kernel"

    def load(self, path):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        latent = blob["samples"]
        _log(f"loaded latent {tuple(latent.shape)} {latent.dtype} <- {path}")
        return ({"samples": latent},)


class QIRVAEDecode:
    """Production VAEDecode with residency / tiling / memory instrumentation."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "residency": (["keep", "exclusive"], {"default": "keep"}),
                "tiled": ("BOOLEAN", {"default": False}),
                "tile_size": (
                    "INT",
                    {"default": 512, "min": 0, "max": 4096, "step": 32},
                ),
                "overlap": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 32}),
                "tag": ("STRING", {"default": "vae"}),
                "ops_profile": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "qir_kernel"

    def _decode_impl(self, vae, latent, tiled, tile_size, overlap):
        if not tiled:
            return vae.decode(latent)
        tile_size = int(tile_size)
        overlap = int(overlap)
        if tile_size < overlap * 4:
            overlap = tile_size // 4
        compression = vae.spacial_compression_decode()
        images = vae.decode_tiled(
            latent,
            tile_x=tile_size // compression,
            tile_y=tile_size // compression,
            overlap=overlap // compression,
            tile_t=None,
            overlap_t=None,
        )
        if len(images.shape) == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return images

    def decode(self, samples, vae, residency, tiled, tile_size, overlap, tag, ops_profile):
        import comfy.model_management as mm

        out_dir = _ensure_dir(LAB_DIR)
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]

        dev = mm.get_torch_device()
        rec = {
            "tag": tag,
            "residency": residency,
            "tiled": bool(tiled),
            "tile_size": int(tile_size),
            "overlap": int(overlap),
            "latent_shape": list(latent.shape),
            "latent_dtype": str(latent.dtype),
            "latent_sha256": _sha_tensor(latent),
        }

        if residency == "exclusive":
            torch.cuda.synchronize()
            before_alloc = torch.cuda.memory_allocated()
            before_vram = _read_vram()
            dropped = 0
            if os.environ.get("QIR12_DROP_FUSED", "0").lower() not in ("", "0", "false", "no"):
                # The QIR fused-QKV node caches one fused weight per block on the
                # Attention module; model detach does not see it. Drop the copies
                # before releasing the model so the VAE gets the VRAM (VR05).
                for lm in list(mm.current_loaded_models):
                    root = getattr(lm.model, "model", None)
                    if root is None:
                        continue
                    for mod in root.modules():
                        if getattr(mod, "_qir_fused_weight", None) is not None:
                            mod._qir_fused_weight = None
                            dropped += 1
            mm.free_memory(1e32, dev)
            gc.collect()
            mm.soft_empty_cache()
            torch.cuda.synchronize()
            rec["fused_weights_dropped"] = dropped
            rec["residency_before_alloc_bytes"] = int(before_alloc)
            rec["residency_before_vram_bytes"] = before_vram
            rec["residency_after_alloc_bytes"] = int(torch.cuda.memory_allocated())
            rec["residency_after_vram_bytes"] = _read_vram()

        hooks = []
        if os.environ.get("QIR12_VAE_STAGE_EMPTY", "0").lower() not in ("", "0", "false", "no"):
            # Release cached allocator blocks between decoder stages. Pure
            # allocator management: no tensor values change. Targets the
            # reserved-vs-live gap that dominates the 2048 untiled peak.
            fsm = getattr(vae, "first_stage_model", None)
            dec = getattr(fsm, "decoder", None)
            stages = []
            if dec is not None:
                mid = getattr(dec, "middle", None)
                ups = getattr(dec, "upsamples", None)
                if mid is not None:
                    stages.append(mid)
                if ups is not None:
                    stages.extend(list(ups.children()))
            for mod in stages:

                def _hook(m, i, o):
                    torch.cuda.empty_cache()

                hooks.append(mod.register_forward_hook(_hook))
            rec["stage_empty_hooks"] = len(hooks)
            rec["stage_empty_debug"] = {
                "vae": type(vae).__name__,
                "fsm": type(fsm).__name__ if fsm is not None else None,
                "has_decoder": bool(dec is not None),
                "has_upsamples": bool(getattr(dec, "upsamples", None) is not None)
                if dec is not None
                else False,
                "has_middle": bool(getattr(dec, "middle", None) is not None)
                if dec is not None
                else False,
            }

        torch.cuda.reset_peak_memory_stats()
        mon = VramSampler()
        mon.start()
        t0 = time.perf_counter()
        prof = None
        try:
            if ops_profile:
                prof = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=False,
                    profile_memory=False,
                )
                prof.__enter__()
            images, ms = _event_time(
                lambda: self._decode_impl(vae, latent, tiled, tile_size, overlap)
            )
        finally:
            for h in hooks:
                h.remove()
            if prof is not None:
                prof.__exit__(None, None, None)
            wall = time.perf_counter() - t0
            mon.stop()

        rec["decode_gpu_ms"] = round(ms, 3)
        rec["decode_wall_s"] = round(wall, 4)
        rec["peak_device_vram_bytes"] = int(mon.peak)
        rec["peak_vram_mb"] = round(mon.peak / 2**20, 1)
        rec["torch_peak_alloc_bytes"] = int(torch.cuda.max_memory_allocated())
        rec["torch_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        rec["torch_allocated_after_bytes"] = int(torch.cuda.memory_allocated())
        rec["image_shape"] = list(images.shape)
        rec["image_sha256"] = _sha_tensor(_to_uint8_image(images))

        # sample trace (downsampled) for the memory timeline
        step = max(1, len(mon.samples) // 400)
        rec["vram_timeline"] = mon.samples[::step]

        if prof is not None:
            rows = []
            for e in prof.key_averages():
                rows.append(
                    {
                        "key": e.key,
                        "count": e.count,
                        "self_cuda_ms": round(e.self_device_time_total / 1000.0, 4),
                        "cuda_ms": round(e.device_time_total / 1000.0, 4),
                    }
                )
            rows.sort(key=lambda r: -r["self_cuda_ms"])
            rec["ops"] = rows[:200]

        path = os.path.join(out_dir, f"vae_{tag}_{int(time.time())}.json")
        with open(path, "w") as f:
            json.dump(rec, f, indent=1)
        _log(
            f"vae decode {tag} residency={residency} tiled={tiled} "
            f"gpu={ms:.1f}ms peak={rec['peak_vram_mb']}MB -> {path}"
        )
        return (images,)


class QIRNullOut:
    """Output-node marker that forwards LATENT unchanged (trace-only runs)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "pass_through"
    CATEGORY = "qir_kernel"
    OUTPUT_NODE = True

    def pass_through(self, samples):
        return (samples,)


class QIRVAEMemProbe:
    """Decode a latent with a hard residency release, discarding the image.

    Used by the Pareto search to measure peak VRAM / latency without running
    the PNG conversion path.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "residency": (["keep", "exclusive"], {"default": "keep"}),
                "tiled": ("BOOLEAN", {"default": False}),
                "tile_size": ("INT", {"default": 512, "min": 0, "max": 4096, "step": 32}),
                "overlap": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 32}),
                "tag": ("STRING", {"default": "probe"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "qir_kernel"

    def decode(self, samples, vae, residency, tiled, tile_size, overlap, tag):
        return QIRVAEDecode().decode(samples, vae, residency, tiled, tile_size, overlap, tag, False)


_ATTN_LIB = os.environ.get("QIR12_ATTN_LIB", "")


_CONV2D_INSTALLED = False


def _install_vae_conv2d():
    """Run T=1, temporal-kernel-1 CausalConv3d modules as 2D convolutions.

    Mathematically identical for T=1 (kernel_t=1); the point is to reach
    MIOpen's 2D convolution instead of the decomposed 3D path. Different
    reduction order, so this is a performance/numerical-research profile,
    never a Tier-S path.
    """
    global _CONV2D_INSTALLED
    if _CONV2D_INSTALLED:
        return
    import comfy.ldm.wan.vae as wv
    import torch.nn.functional as F

    orig = wv.CausalConv3d.forward

    def forward(self, x, cache_x=None, cache_list=None, cache_idx=None):
        if (
            cache_list is None
            and x.ndim == 5
            and x.shape[2] == 1
            and self.weight is not None
            and self.weight.shape[2] == 1
            and getattr(self, "_padding", 0) == 0
        ):
            w = self.weight[:, :, 0]
            b = self.bias
            out = F.conv2d(
                x[:, :, 0],
                w,
                b,
                stride=tuple(self.stride[1:]),
                padding=tuple(self.padding[1:]),
                dilation=tuple(self.dilation[1:]),
                groups=self.groups,
            )
            return out.unsqueeze(2)
        return orig(self, x, cache_x, cache_list, cache_idx)

    wv.CausalConv3d.forward = forward
    _CONV2D_INSTALLED = True
    _log("QIR12 VAE T=1 CausalConv3d -> conv2d installed")


if os.environ.get("QIR12_VAE_CONV2D", "0").lower() not in ("", "0", "false", "no"):
    _install_vae_conv2d()


def _install_attn_lib(path):
    """Route the unmasked INT8 attention launch to a research .so.

    Loads a comfy-kitchen HIP extension build and calls its exported
    launch_sage_int8_attn directly with the packed layouts the installed
    quantizer produced. Masked calls stay on the installed backend (the
    prefix pass is ~0.1 ms/step at these prompt lengths).
    """
    import ctypes

    from comfy_kitchen.backends import hip as hb

    lib = ctypes.CDLL(path)
    fn = lib.launch_sage_int8_attn
    fn.restype = None
    fn.argtypes = (
        [ctypes.c_void_p] * 8
        + [ctypes.c_int64] * 4
        + [ctypes.c_int]
        + [ctypes.c_int] * 9
        + [ctypes.c_int64] * 7
        + [ctypes.c_int64] * 3
        + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
    )
    orig = hb.sage_int8_attend

    def attend(
        q_int8,
        k_int8,
        v_int8,
        q_scale,
        k_scale,
        v_scale,
        *,
        attention_scale,
        attn_mask,
        output_dtype,
        cta_k=64,
    ):
        if attn_mask is not None:
            return orig(
                q_int8,
                k_int8,
                v_int8,
                q_scale,
                k_scale,
                v_scale,
                attention_scale=attention_scale,
                attn_mask=attn_mask,
                output_dtype=output_dtype,
                cta_k=cta_k,
            )
        b, hq, lq, hd = q_int8.shape
        hkv = k_int8.shape[1]
        lk = k_int8.shape[2]
        padded_k = ((lk + cta_k - 1) // cta_k) * cta_k
        padded_q = ((lq + 127) // 128) * 128
        out = torch.empty((b, hq, lq, hd), dtype=output_dtype, device=q_int8.device)
        code = 2 if output_dtype == torch.bfloat16 else 1
        stream = torch.cuda.current_stream(q_int8.device).cuda_stream
        fn(
            q_int8.data_ptr(),
            k_int8.data_ptr(),
            v_int8.data_ptr(),
            out.data_ptr(),
            q_scale.data_ptr(),
            k_scale.data_ptr(),
            v_scale.data_ptr(),
            None,
            0,
            0,
            0,
            0,
            0,
            cta_k,
            b,
            lq,
            lk,
            padded_q,
            hq,
            hkv,
            hd,
            padded_k // 16,
            hq * lq * hd,
            lq * hd,
            hkv * lk * hd,
            lk * hd,
            hkv * hd * padded_k,
            hd * padded_k,
            padded_k,
            hq * lq * hd,
            lq * hd,
            hd,
            float(attention_scale),
            code,
            ctypes.c_void_p(stream),
        )
        return out

    hb.sage_int8_attend = attend
    _log(f"QIR12 attention launch redirected to {path}")


if _ATTN_LIB:
    _install_attn_lib(_ATTN_LIB)


def _install_attention_trace(out_dir):
    import comfy.ldm.qwen_image21.model as m21

    os.makedirs(out_dir, exist_ok=True)
    jsonl = os.path.join(out_dir, "attention.jsonl")
    dump_step = int(os.environ.get("QIR12_ATTN_DUMP_STEP", "-1"))
    dump_block = int(os.environ.get("QIR12_ATTN_DUMP_BLOCK", "-1"))
    state = {"step": 0, "calls": [], "block": 0}

    orig_attn = m21.optimized_attention

    def traced_attn(q, k, v, heads, **kwargs):
        def shape(t):
            try:
                return list(t.peek().shape)
            except Exception:  # noqa: BLE001
                try:
                    return list(t.shape)
                except Exception:  # noqa: BLE001
                    return None

        pref = kwargs.get("preferred_attention")
        method = getattr(pref, "method", None) if pref is not None else None
        q_shape, k_shape, v_shape = shape(q), shape(k), shape(v)
        qtensor = getattr(q, "tensor", None)
        dtype = str(qtensor.dtype) if qtensor is not None else None
        has_mask = kwargs.get("mask") is not None
        dump = state["step"] == dump_step and state["block"] == dump_block
        blob = None
        if dump:
            blob = {
                "step": state["step"],
                "block": state["block"],
                "heads": heads,
                "q": q.peek().detach().to("cpu", copy=True),
                "k": k.peek().detach().to("cpu", copy=True),
                "v": v.peek().detach().to("cpu", copy=True),
                "mask": kwargs.get("mask"),
            }
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = orig_attn(q, k, v, heads, **kwargs)
        end.record()
        if blob is not None:
            blob["out"] = out.detach().to("cpu", copy=True)
            path = os.path.join(out_dir, f"attn_dump_s{state['step']}_b{state['block']}.pt")
            torch.save(blob, path)
            _log(f"attention dump -> {path}")
        rec = {
            "step": state["step"],
            "block": state["block"],
            "q_shape": q_shape,
            "k_shape": k_shape,
            "v_shape": v_shape,
            "heads": heads,
            "dtype": dtype,
            "mask": has_mask,
            "preferred": method,
            "_start": start,
            "_end": end,
        }
        state["calls"].append(rec)
        state["block"] += 1
        return out

    m21.optimized_attention = traced_attn

    orig_forward = m21.QwenImage21Transformer2DModel.forward
    step_counter = {"n": 0}

    def traced_forward(self, x, timestep, context, *args, **kwargs):
        state["step"] = step_counter["n"]
        step_counter["n"] += 1
        state["block"] = 0
        state["calls"] = []
        out = orig_forward(self, x, timestep, context, *args, **kwargs)
        torch.cuda.synchronize()
        rows = []
        for r in state["calls"]:
            r = dict(r)
            r["attn_gpu_ms"] = round(r.pop("_start").elapsed_time(r.pop("_end")), 4)
            rows.append(r)
        with open(jsonl, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        _log(f"attention trace step {state['step']}: {len(rows)} calls -> {jsonl}")
        return out

    m21.QwenImage21Transformer2DModel.forward = traced_forward
    _log(f"QIR12 attention trace installed -> {jsonl}")


if ATTN_DIR:
    _install_attention_trace(ATTN_DIR)


NODE_CLASS_MAPPINGS = {
    "QIRLatentSave": QIRLatentSave,
    "QIRLatentLoad": QIRLatentLoad,
    "QIRVAEDecode": QIRVAEDecode,
    "QIRVAEMemProbe": QIRVAEMemProbe,
    "QIRNullOut": QIRNullOut,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "QIRLatentSave": "QIR Latent Save",
    "QIRLatentLoad": "QIR Latent Load",
    "QIRVAEDecode": "QIR VAE Decode",
    "QIRVAEMemProbe": "QIR VAE Memory Probe",
    "QIRNullOut": "QIR Null Output",
}
