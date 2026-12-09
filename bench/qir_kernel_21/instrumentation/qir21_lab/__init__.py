"""QIR-KERNEL-2.1 research instrumentation (inert unless env vars are set).

  QIR_TRACE_DIR=<dir>          save every DiT forward (x, timestep, context, out)
  QIR_GEMM_CAPTURE_DIR=<dir>   save one real-activation slice per BF16 Linear shape
  QIR_GEMM_CAPTURE_ROWS=<n>    rows per capture (default 256)

Nodes: QIRCondLoader (frozen conditioning), QIRLatentSave, QIRNullOut.
This node changes nothing unless one of the above env vars is set or its nodes
are placed in a workflow.  It is research instrumentation, not a product path.
"""

from __future__ import annotations

import json
import os
import time

import torch

TRACE_DIR = os.environ.get("QIR_TRACE_DIR", "")
CAPTURE_DIR = os.environ.get("QIR_GEMM_CAPTURE_DIR", "")
CAPTURE_ROWS = int(os.environ.get("QIR_GEMM_CAPTURE_ROWS", "256"))
CAPTURE_KEYS = {x for x in os.environ.get("QIR_GEMM_CAPTURE_KEYS", "").split(",") if x}
_state = {"calls": 0, "captured": 0}


def _log(msg):
    print(f"[qir21_lab] {msg}", flush=True)


def _install_trace():
    import comfy.ldm.qwen_image21.model as m21

    os.makedirs(TRACE_DIR, exist_ok=True)
    orig = m21.QwenImage21Transformer2DModel.forward

    def traced(self, x, timestep, context, *args, **kwargs):
        idx = _state["calls"]
        _state["calls"] += 1
        out = orig(self, x, timestep, context, *args, **kwargs)
        try:
            ts = float(timestep.flatten()[0].item())
        except Exception:  # noqa: BLE001
            ts = -1.0
        rec = {
            "idx": idx,
            "timestep": ts,
            "x": x.detach().to("cpu", copy=True),
            "context": context.detach().to("cpu", copy=True),
            "out": out.detach().to("cpu", copy=True) if torch.is_tensor(out) else out,
        }
        torch.save(rec, os.path.join(TRACE_DIR, f"t{idx:04d}_s{ts:.6f}.pt"))
        return out

    m21.QwenImage21Transformer2DModel.forward = traced
    _log(f"DiT trace installed -> {TRACE_DIR}")


def _install_capture():
    import torch.nn.functional as F

    os.makedirs(CAPTURE_DIR, exist_ok=True)
    orig = F.linear
    seen = set()

    def capped(inp, weight, bias=None):
        try:
            if inp.dim() >= 2 and inp.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
                m = int(inp.numel() // inp.shape[-1])
                n = int(weight.shape[0])
                k = int(weight.shape[1])
                key = f"{m}x{n}x{k}"
                if CAPTURE_KEYS and key not in CAPTURE_KEYS:
                    return orig(inp, weight, bias)
                if key not in seen:
                    seen.add(key)
                    rows = min(CAPTURE_ROWS, m)
                    x = inp.reshape(-1, inp.shape[-1])[:rows].detach().cpu().clone()
                    torch.save(
                        {"key": key, "rows": rows, "x": x, "bias": bias is not None},
                        os.path.join(CAPTURE_DIR, f"{key}.pt"),
                    )
                    _state["captured"] += 1
                    _log(f"captured GEMM activation {key} rows={rows}")
        except Exception as exc:  # noqa: BLE001
            _log(f"GEMM capture failed: {exc}")
        return orig(inp, weight, bias)

    F.linear = capped


class QIRCondLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"cond_path": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "load"
    CATEGORY = "qir_kernel"

    def load(self, cond_path):
        blob = torch.load(cond_path, map_location="cpu", weights_only=False)
        cond = blob["cond"]
        extra = blob.get("extra", {})
        return ([[cond, extra]],)


class QIRLatentSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "path": ("STRING", {"default": ""})}}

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


class QIRLatentLoader:
    """Load a frozen initial latent instead of EmptyLatentImage."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent_path": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"
    CATEGORY = "qir_kernel"

    def load(self, latent_path):
        blob = torch.load(latent_path, map_location="cpu", weights_only=False)
        return ({"samples": blob["samples"]},)


class QIRVAEDecodeSave:
    """VAEDecode, plus a raw float image tensor receipt."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "path": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "qir_kernel"

    def decode(self, vae, samples, path):
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        images = vae.decode(latent)
        if len(images.shape) == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        cpu = images.detach().to("cpu", copy=True)
        torch.save({"image": cpu, "shape": list(cpu.shape), "dtype": str(cpu.dtype)}, path)
        _log(f"saved VAE float {tuple(cpu.shape)} {cpu.dtype} -> {path}")
        return (images,)

class QIRNullOut:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "pass_through"
    CATEGORY = "qir_kernel"
    OUTPUT_NODE = True

    def pass_through(self, samples):
        return (samples,)


class QIRLabState:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "report"
    CATEGORY = "qir_kernel"

    def report(self):
        return (json.dumps(_state),)


PEAK_PATH = os.environ.get("QIR_PEAK_PATH", "")
if PEAK_PATH:
    try:
        torch.cuda.reset_peak_memory_stats()
        _log("reset torch peak memory stats at startup")
    except Exception as exc:  # noqa: BLE001
        _log(f"peak reset failed: {exc}")


class QIRPeakStats:
    """Pass-through image node that records and resets process peak memory."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "record"
    CATEGORY = "qir_kernel"
    OUTPUT_NODE = True

    def record(self, images):
        rec = {
            "ts": time.time(),
            "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
            "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
        }
        if PEAK_PATH:
            os.makedirs(os.path.dirname(PEAK_PATH) or ".", exist_ok=True)
            with open(PEAK_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        torch.cuda.reset_peak_memory_stats()
        return (images,)


class QIRPeakLatent:
    """Pass-through latent node that records/reset peak after DiT."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "phase": ("STRING", {"default": "dit"})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "record"
    CATEGORY = "qir_kernel"
    OUTPUT_NODE = True

    def record(self, samples, phase):
        rec = {
            "ts": time.time(),
            "phase": phase,
            "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
            "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
        }
        if PEAK_PATH:
            os.makedirs(os.path.dirname(PEAK_PATH) or ".", exist_ok=True)
            with open(PEAK_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        torch.cuda.reset_peak_memory_stats()
        return (samples,)


NODE_CLASS_MAPPINGS = {
    "QIRCondLoader": QIRCondLoader,
    "QIRLatentLoader": QIRLatentLoader,
    "QIRLatentSave": QIRLatentSave,
    "QIRVAEDecodeSave": QIRVAEDecodeSave,
    "QIRNullOut": QIRNullOut,
    "QIRLabState": QIRLabState,
    "QIRPeakStats": QIRPeakStats,
    "QIRPeakLatent": QIRPeakLatent,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "QIRCondLoader": "QIR Frozen Conditioning",
    "QIRLatentLoader": "QIR Frozen Latent",
    "QIRVAEDecodeSave": "QIR VAE Decode + Float Save",
    "QIRLatentSave": "QIR Latent Save",
    "QIRNullOut": "QIR Null Output",
    "QIRLabState": "QIR Lab State",
    "QIRPeakStats": "QIR Peak Stats",
    "QIRPeakLatent": "QIR Peak Latent",
}

if TRACE_DIR:
    _install_trace()
if CAPTURE_DIR:
    _install_capture()
