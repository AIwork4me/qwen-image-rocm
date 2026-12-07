"""QIR-GEMM-1.1 opt-in research node (RDNA3 gfx1100 INT8 WMMA GEMM).

Disabled unless QIR_GEMM11=1. When enabled it replaces only the plain
ConvRot-INT8 projection path (no bias, BF16 output, group 256) with the
QIR XOR-swizzled LDS GEMM. The activation quantizer remains
comfy_kitchen's exact ConvRot quantizer, and the integer accumulations,
scales and BF16 epilogue are unchanged, so the output is bitwise
identical to the comfy_kitchen INT8 WMMA path (verified per shape).

QIR_GEMM11_LIB overrides the shared-library path.
QIR_GEMM11_CFG overrides the tile config id (default: per-shape dispatch).
"""

from __future__ import annotations

import ctypes
import os

import torch

ENABLED = os.environ.get("QIR_GEMM11", "0").lower() not in ("", "0", "false", "no")
LIB_PATH = os.environ.get(
    "QIR_GEMM11_LIB", os.path.join(os.path.dirname(__file__), "libqirgemm.so")
)
CFG_OVERRIDE = os.environ.get("QIR_GEMM11_CFG", "")
LOG = os.environ.get("QIR_GEMM11_LOG", "")

_state = {"calls": 0, "elements": 0, "fallbacks": 0, "errors": 0, "shapes": {}}


def _log(msg):
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    else:
        print(f"[qir_gemm11] {msg}", flush=True)


if ENABLED:
    _lib = ctypes.CDLL(LIB_PATH)
    _lib.qir_gemm_launch.restype = ctypes.c_int
    _lib.qir_gemm_launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    _lib.qir_last_error.restype = ctypes.c_int
    _lib.qir_cfg_name.restype = ctypes.c_char_p
    _lib.qir_cfg_name.argtypes = [ctypes.c_int]
    _log(f"loaded {LIB_PATH}")


def _pick_cfg(m: int, n: int, k: int) -> int:
    if CFG_OVERRIDE:
        return int(CFG_OVERRIDE)
    # XOR 128x128x128, 8 waves, group 16: best or within noise of the best
    # measured tile for all four Qwen-Image 2.1 projection shapes.
    return 3


def _eligible(weight, x, bias, out_dtype=None, input_act=None):
    from comfy_kitchen.tensor import QuantizedTensor

    if not isinstance(weight, QuantizedTensor):
        return False
    if weight._layout_cls != "TensorWiseINT8Layout":
        return False
    p = weight._params
    if getattr(p, "transposed", False) or not getattr(p, "convrot", False):
        return False
    if int(getattr(p, "convrot_groupsize", 256)) != 256:
        return False
    if bias is not None or x.dtype != torch.bfloat16:
        return False
    k_act = x.shape[-1] // 2 if input_act == "swiglu" else x.shape[-1]
    if k_act != weight.shape[-1] or weight._qdata.dtype != torch.int8:
        return False
    if x.shape[-1] % 256 != 0 or k_act % 256 != 0:
        return False
    if out_dtype is not None and out_dtype != torch.bfloat16:
        return False
    return True


def _run(x2d, weight, input_act=None, orig_shape=None):
    from comfy_kitchen.backends import hip

    m, k_in = x2d.shape
    k = k_in // 2 if input_act == "swiglu" else k_in
    q, sa = (
        hip._rotate_quant_int8(x2d, 256, input_act, None, 0.0)
        if input_act
        else hip._rotate_quant_int8(x2d, 256)
    )
    wq = weight._qdata.contiguous()
    sb = weight._params.scale.reshape(-1).contiguous()
    n = wq.shape[0]
    if wq.shape[1] != k:
        raise RuntimeError(f"qir_gemm11 K mismatch: weight {tuple(wq.shape)} vs act {k}")
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x2d.device)
    cfg = _pick_cfg(m, n, k)
    stream = torch.cuda.current_stream().cuda_stream
    rc = _lib.qir_gemm_launch(
        q.data_ptr(),
        wq.data_ptr(),
        out.data_ptr(),
        sa.data_ptr(),
        sb.data_ptr(),
        m,
        n,
        k,
        n,
        cfg,
        ctypes.c_void_p(stream),
    )
    err = _lib.qir_last_error() if rc == 0 else -1000 - rc
    if rc != 0 or err != 0:
        raise RuntimeError(f"qir_gemm11 launch failed cfg={cfg} rc={rc} hip={err}")
    _state["calls"] += 1
    _state["elements"] += m * n
    key = f"{m}x{n}x{k}"
    _state["shapes"][key] = _state["shapes"].get(key, 0) + 1
    oshape = tuple(orig_shape) if orig_shape is not None else tuple(x2d.shape)
    return out.reshape(*oshape[:-1], n)


def _install():
    import comfy.quant_ops
    import comfy_kitchen.tensor.base as ckbase
    from comfy_kitchen.tensor import QuantizedTensor

    layout_cls = comfy.quant_ops.TensorWiseINT8Layout
    op = torch.ops.aten.linear.default
    orig = ckbase._LAYOUT_DISPATCH_TABLE[op][layout_cls]

    def qir_linear_handler(qt, args, kwargs):
        x = args[0]
        w = args[1]
        bias = args[2] if len(args) > 2 else None
        out_dtype = kwargs.get("out_dtype", None)
        if not isinstance(x, QuantizedTensor) and _eligible(w, x, bias, out_dtype):
            try:
                x2d = x.reshape(-1, x.shape[-1]).contiguous()
                return _run(x2d, w, orig_shape=x.shape)
            except Exception as exc:  # noqa: BLE001
                _state["errors"] += 1
                _log(f"linear fallback: {exc!r}")
        _state["fallbacks"] += 1
        return orig(qt, args, kwargs)

    ckbase.register_layout_op(op, layout_cls)(qir_linear_handler)

    orig_lia = layout_cls.linear_input_act.__func__

    def qir_linear_input_act(
        cls,
        weight,
        x,
        bias=None,
        input_act=None,
        input_act_weight=None,
        input_act_eps=0.0,
        residual=None,
        residual_scale=None,
    ):
        if (
            input_act == "swiglu"
            and residual is None
            and input_act_weight is None
            and _eligible(weight, x.reshape(-1, x.shape[-1]), bias, input_act="swiglu")
        ):
            try:
                return _run(
                    x.reshape(-1, x.shape[-1]).contiguous(), weight, "swiglu", orig_shape=x.shape
                )
            except Exception as exc:  # noqa: BLE001
                _state["errors"] += 1
                _log(f"swiglu fallback: {exc!r}")
        _state["fallbacks"] += 1
        return orig_lia(
            cls,
            weight,
            x,
            bias,
            input_act,
            input_act_weight,
            input_act_eps,
            residual,
            residual_scale,
        )

    layout_cls.linear_input_act = classmethod(qir_linear_input_act)
    _log("QIR GEMM 1.1 handler installed (plain + swiglu ConvRot INT8 paths)")


class QIRGemm11State:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "state"
    CATEGORY = "qir_kernel"

    def state(self):
        import json

        return (json.dumps(_state),)


NODE_CLASS_MAPPINGS = {"QIRGemm11State": QIRGemm11State}
NODE_DISPLAY_NAME_MAPPINGS = {"QIRGemm11State": "QIR GEMM 1.1 State"}

if ENABLED:
    _install()
