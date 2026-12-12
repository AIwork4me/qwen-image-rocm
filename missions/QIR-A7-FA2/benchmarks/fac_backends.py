#!/usr/bin/env python3
"""QIR-A7-FA2 backend registry: lazy loaders for every competition participant.

All backends expose: fn(q,k,v,H) -> (1,N,H*D) bf16 product-layout output,
i.e. the COMPLETE operator path from the product call convention (layout
conversion / padding / slicing costs included), per FAC12.
"""
from __future__ import annotations
import os
from pathlib import Path

import torch

HOME = Path.home()
FA05_SRC = HOME / "qir/a7_fa2/src/flash-attention-v2-RDNA3-minimal/rocwmma_fattn"
WMMA_INC = HOME / "qir/a7_fa2/src/rocWMMA/library/include"
INC_EXTRA = HOME / "qir/a7_fa2/inc_extra"
FA05_BUILD = HOME / "qir/a7_fa2/build/fa05"
DEVLIB = Path(torch.__file__).parent.parent / "_rocm_sdk_core/lib/llvm/amdgcn/bitcode"

_fa05_ext = None

def load_fa05():
    """Repeerc RDNA3 rocwmma FA2 — official build flags from its FlashAttn.py."""
    global _fa05_ext
    if _fa05_ext is None:
        import torch.utils.cpp_extension  # noqa: F401
        os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx1100")
        FA05_BUILD.mkdir(parents=True, exist_ok=True)
        _fa05_ext = torch.utils.cpp_extension.load(
            name="flash_attn_wmma",
            sources=[str(FA05_SRC / "host.cpp"), str(FA05_SRC / "kernel_bf16.cu"),
                     str(FA05_SRC / "kernel_fp16.cu")],
            extra_cuda_cflags=[
                f"--rocm-device-lib-path={DEVLIB}",
                "-U__HIP_NO_HALF_OPERATORS__",
                "-U__HIP_NO_HALF_CONVERSIONS__",
                "-U__HIP_NO_HALF2_OPERATORS__",
                "-Ofast", "-save-temps",
                "-DROCWMMA_ARCH_GFX1100=1", "-DROCWMMA_ARCH_GFX1101=1",
                "-DROCWMMA_ARCH_GFX1102=1", "-DROCWMMA_ARCH_GFX1103=1",
                "-DROCWMMA_ARCH_GFX11=1", "-DROCWMMA_WAVE32_MODE=1",
                "-DROCWMMA_BLOCK_DIM_16_SUPPORTED=1",
                "-mcumode", "-ffast-math", "-fgpu-flush-denormals-to-zero",
            ],
            extra_include_paths=[str(WMMA_INC), str(INC_EXTRA)],
            build_directory=str(FA05_BUILD), verbose=False)
    return _fa05_ext

def run_fa05(q, k, v, H):
    """operator: product layout (1,N,H*D) in/out, non-causal, D=128 -> Br=64 Bc=128.
    ext.forward expects 4-D (B,N,H,D) with permute_NH=True; zero-copy views,
    in-operator padding + output slicing; reshape back to product layout."""
    ext = load_fa05()
    B, Nq, HD = q.shape
    D = HD // H
    ret = ext.forward(q.view(B, Nq, H, D), k.view(B, -1, H, D), v.view(B, -1, H, D),
                      64, 128, False, D ** -0.5, True)
    return ret[0].reshape(B, Nq, HD)

def run_fa05_kernel_only(qh, kh, vh):
    """head layout (1,H,L,D) contiguous; kernel + in-kernel pad/slice only."""
    ext = load_fa05()
    D = qh.shape[-1]
    ret = ext.forward(qh, kh, vh, 64, 128, False, D ** -0.5, False)
    return ret[0]
