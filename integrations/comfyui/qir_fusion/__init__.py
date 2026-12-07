"""QIR-KERNEL-1.0 research instrumentation (opt-in, fail-closed).

Two independent features, both disabled unless the environment variable is set:

  QIR_FUSE_QKV=1        Fuse the Qwen-Image 2.1 single-stream to_q/to_k/to_v
                        projections into one GEMM per block.
  QIR_FUSE_QKV_MODE     "replace" (default) frees the three source weights after
                        building the fused tensor, so persistent VRAM is not
                        duplicated; "duplicate" keeps them for A/B memory
                        accounting.
  QIR_TRACE_DIR=<dir>    Record every DiT forward (x, sigma, context, output)
                        to <dir>/t{call:04d}_s{sigma:.6f}.pt for numerical
                        qualification. Recording is CPU-side (torch.save) and
                        must never be used during timed performance runs.

This custom node does not change ComfyUI defaults: without the env vars it is
inert. It is research code, not a production dispatch path.
"""

import os

import torch

FUSE = os.environ.get("QIR_FUSE_QKV", "0").lower() not in ("", "0", "false", "no")
CONTIG_QKV = os.environ.get("QIR12_CONTIG_QKV", "0").lower() not in ("", "0", "false", "no")
FUSE_MODE = os.environ.get("QIR_FUSE_QKV_MODE", "replace")
TRACE_DIR = os.environ.get("QIR_TRACE_DIR", "")
TRACE_BLOCKS = os.environ.get("QIR_TRACE_BLOCKS", "0").lower() in ("1", "true", "yes")
PROFILE_DIR = os.environ.get("QIR_PROFILE_DIR", "")
PROFILE_CALL = int(os.environ.get("QIR_PROFILE_CALL", "2"))

_state = {"calls": 0, "fused_blocks": 0, "freed_params": 0, "fusion_builds": 0, "profiled": 0}


def _log(msg):
    print(f"[qir_fusion] {msg}", flush=True)


def _fused_quantized(ws):
    from comfy_kitchen.tensor import QuantizedTensor

    p0 = ws[0]._params
    if any(w._layout_cls != ws[0]._layout_cls for w in ws):
        raise RuntimeError("QIR fused QKV: mixed quant layouts")
    if any(getattr(w._params, "convrot", False) != getattr(p0, "convrot", False) for w in ws):
        raise RuntimeError("QIR fused QKV: mixed convrot flags")
    if any(
        getattr(w._params, "convrot_groupsize", 256) != getattr(p0, "convrot_groupsize", 256)
        for w in ws
    ):
        raise RuntimeError("QIR fused QKV: mixed convrot group sizes")
    qdata = torch.cat([w._qdata for w in ws], dim=0)
    scales = [w._params.scale for w in ws]
    if all(s.dim() > 0 for s in scales):
        scale = torch.cat(scales, dim=0)
    else:
        if any(not torch.equal(s, scales[0]) for s in scales):
            raise RuntimeError("QIR fused QKV: scalar scales differ")
        scale = scales[0]
    out_rows = sum(w._params.orig_shape[0] for w in ws)
    params = type(p0)(
        scale=scale,
        orig_dtype=p0.orig_dtype,
        orig_shape=(out_rows, p0.orig_shape[1]),
        is_weight=True,
        convrot=getattr(p0, "convrot", False),
        convrot_groupsize=getattr(p0, "convrot_groupsize", 256),
    )
    return QuantizedTensor(qdata, ws[0]._layout_cls, params)


def _build_fused(attn, x):
    import comfy.model_management as mm

    mods = [attn.to_q, attn.to_k, attn.to_v]
    dev = x.device
    ws = [mm.cast_to_device(m.weight, dev, None) for m in mods]
    from comfy_kitchen.tensor import QuantizedTensor

    if all(isinstance(w, QuantizedTensor) for w in ws):
        fused = _fused_quantized(ws)
        kind = "int8:" + ws[0]._layout_cls
    else:
        ws = [w.dequantize() if isinstance(w, QuantizedTensor) else w for w in ws]
        fused = torch.cat([w.to(dev) for w in ws], dim=0)
        kind = "float:" + str(fused.dtype)
    if FUSE_MODE == "replace":
        for m in mods:
            if getattr(m, "weight", None) is not None:
                m.weight = None
                _state["freed_params"] += 1
    elif FUSE_MODE != "duplicate":
        raise RuntimeError(f"unknown QIR_FUSE_QKV_MODE={FUSE_MODE}")
    _state["fused_blocks"] += 1
    _state["fusion_builds"] += 1
    _log(f"fused QKV block {_state['fused_blocks']} kind={kind} mode={FUSE_MODE}")
    return fused


def _fused_forward(self, x, pe, attn_fn, prefix_len, transformer_options={}):
    fused = getattr(self, "_qir_fused_weight", None)
    if fused is None:
        fused = _build_fused(self, x)
        self._qir_fused_weight = fused
    B, N, _ = x.shape
    inner = fused.shape[0] // 3
    qkv = torch.nn.functional.linear(x.reshape(-1, x.shape[-1]), fused)
    qkv = qkv.reshape(B, N, fused.shape[0])
    q, k, v = qkv.split(inner, dim=-1)
    if CONTIG_QKV:
        # QIR12: fused-QKV output slices are strided views; AOTriton flash on
        # block 0 runs ~25% slower on them. Materialize row-contiguous slices
        # (values unchanged) before the attention containers take ownership.
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    q = q.view(B, N, self.heads, -1)
    k = k.view(B, N, self.heads, -1)
    v = v.view(B, N, self.heads, -1)
    # ---- identical remainder to comfy.ldm.qwen_image21.model.Attention.forward
    import comfy.model_management
    import comfy.ops
    import comfy.quant_ops
    from comfy.ldm.flux.math import apply_rope1
    from comfy.ldm.modules.attention import AttentionTensorContainer

    patches = transformer_options.get("patches", {}).get("attn1_patch", [])
    if comfy.model_management.in_training or patches:
        q, k = self.norm_q(q), self.norm_k(k)
        if patches:
            q, k, v, pe = (
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                pe.transpose(1, 2),
            )
            extra_options = {**transformer_options, "img_slice": [prefix_len, N]}
            for p in patches:
                out = p(q, k, v, pe=pe, attn_mask=None, extra_options=extra_options)
                q, k, v, pe = out.get("q", q), out.get("k", k), out.get("v", v), out.get("pe", pe)
            q, k, v, pe = (
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                pe.transpose(1, 2).contiguous(),
            )
        q = apply_rope1(q, pe)
        k = apply_rope1(k, pe)
    else:
        q_scale, _, q_stream = comfy.ops.cast_bias_weight(self.norm_q, q, offloadable=True)
        k_scale, _, k_stream = comfy.ops.cast_bias_weight(self.norm_k, k, offloadable=True)
        q, k = comfy.quant_ops.ck.rms_rope(q, k, pe, q_scale, k_scale, self.norm_q.eps)
        comfy.ops.uncast_bias_weight(self.norm_q, q_scale, None, q_stream)
        comfy.ops.uncast_bias_weight(self.norm_k, k_scale, None, k_stream)
    q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
    return self.to_out[0](attn_fn(q, k, v, self.heads, preferred_attention=self.comfy_attention))


def _install_fusion():
    import comfy.ldm.qwen_image21.model as m21

    orig = m21.Attention.forward
    m21.Attention.forward = _fused_forward
    _log("QIR fused QKV installed (Qwen-Image 2.1 single-stream to_q/k/v -> one GEMM)")
    return orig


def _install_trace():
    import json as _json

    import comfy.ldm.qwen_image21.model as m21

    if TRACE_DIR:
        os.makedirs(TRACE_DIR, exist_ok=True)
    if PROFILE_DIR:
        os.makedirs(PROFILE_DIR, exist_ok=True)
    orig_forward = m21.QwenImage21Transformer2DModel.forward

    def traced(self, x, timestep, context, *args, **kwargs):
        idx = _state["calls"]
        _state["calls"] += 1
        do_profile = bool(PROFILE_DIR) and idx == PROFILE_CALL
        if do_profile:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
                profile_memory=True,
            ) as prof:
                out = orig_forward(self, x, timestep, context, *args, **kwargs)
            torch.cuda.synchronize()
            rows = []
            for e in prof.key_averages(group_by_input_shape=True):
                rows.append(
                    {
                        "key": e.key,
                        "count": e.count,
                        "self_cuda_ms": round(e.self_device_time_total / 1000.0, 4),
                        "cuda_ms": round(e.device_time_total / 1000.0, 4),
                        "self_cpu_ms": round(e.self_cpu_time_total / 1000.0, 4),
                        "input_shapes": str(getattr(e, "input_shapes", "")),
                    }
                )
            rows.sort(key=lambda r: -r["self_cuda_ms"])
            with open(os.path.join(PROFILE_DIR, "key_averages.json"), "w") as f:
                _json.dump({"call_index": idx, "key_averages": rows}, f, indent=2)
            try:
                prof.export_chrome_trace(os.path.join(PROFILE_DIR, "trace.json.gz"))
            except Exception as exc:  # noqa: BLE001
                _log(f"chrome trace export failed: {exc}")
            _log(f"QIR profiled DiT call {idx} -> {PROFILE_DIR}")
            _state["profiled"] += 1
        else:
            out = orig_forward(self, x, timestep, context, *args, **kwargs)
        if TRACE_DIR:
            try:
                ts = float(timestep.flatten()[0].item())
            except Exception:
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
    _log(f"QIR DiT instrumentation installed trace={TRACE_DIR or '-'} profile={PROFILE_DIR or '-'}")

    if TRACE_BLOCKS:
        orig_block = m21.QwenImage21TransformerBlock.forward

        def traced_block(self, x, mod, pe, attn_fn, prefix_len, transformer_options={}):
            out = orig_block(self, x, mod, pe, attn_fn, prefix_len, transformer_options)
            idx = _state.get("block_calls", 0)
            _state["block_calls"] = idx + 1
            if _state["calls"] % 8 == 1 and idx < 4:  # first step, first blocks only
                torch.save(
                    {"block": idx, "out": out.detach().to("cpu", copy=True)},
                    os.path.join(TRACE_DIR, f"block_{_state['calls']:04d}_{idx:02d}.pt"),
                )
            return out

        m21.QwenImage21TransformerBlock.forward = traced_block
        _log("QIR block trace installed (first step, first 4 blocks)")


class QIRFusionState:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "report"
    CATEGORY = "qir_kernel"

    def report(self):
        return (str(_state),)


class QIRCondLoader:
    """Load a frozen text conditioning tensor for numerical A/B tests.

    File format: torch.save({"cond": tensor[, "extra": dict]}, path).
    Used only by qualification runs so two server processes see bit-identical
    conditioning; never part of a production/benchmark path.
    """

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


NODE_CLASS_MAPPINGS = {"QIRFusionState": QIRFusionState, "QIRCondLoader": QIRCondLoader}
NODE_DISPLAY_NAME_MAPPINGS = {
    "QIRFusionState": "QIR Fusion State",
    "QIRCondLoader": "QIR Frozen Cond Loader",
}

_orig_attention = None
if FUSE:
    _orig_attention = _install_fusion()
if TRACE_DIR or PROFILE_DIR:
    _install_trace()
