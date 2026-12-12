#!/usr/bin/env python3
"""FAC03/05 — FA05 bring-up: build Repeerc RDNA3 rocwmma FlashAttention-2
(gfx1100-targeted, unmodified kernel sources) and smoke-test on frozen BDU1024.

Build config = the implementation's own production flags (from its FlashAttn.py):
Br=64 Bc=128 for D=128, -DROCWMMA_ARCH_GFX11*, WAVE32, mcumode, ffast-math.
Only adaptation: include path for rocWMMA headers + venv-matched ROCM_PATH.
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "missions" / "QIR-A7-F0" / "benchmarks"))
from qaf_common import materialize, fp32_ref_chunked, bench, stats, free_mib, ts  # noqa: E402

import torch
import torch.utils.cpp_extension  # noqa: F401  (attribute access requires import)

SP = Path(torch.__file__).parent
SDK = SP.parent / "_rocm_sdk_core"
WMMA_INC = Path.home() / "qir/a7_fa2/src/rocWMMA/library/include"
SRC = Path.home() / "qir/a7_fa2/src/flash-attention-v2-RDNA3-minimal/rocwmma_fattn"
BUILD = Path.home() / "qir/a7_fa2/build/fa05"

os.environ["PYTORCH_ROCM_ARCH"] = "gfx1100"
os.environ["ROCM_PATH"] = str(SDK)

OUT = {"ts_start": ts()}
commit = subprocess.run(["git", "-C", str(SRC.parent), "rev-parse", "HEAD"],
                        capture_output=True, text=True)
OUT["fa05_commit"] = commit.stdout.strip()
wm = subprocess.run(["git", "-C", str(WMMA_INC.parents[1]), "rev-parse", "HEAD"],
                    capture_output=True, text=True)
OUT["rocwmma_commit"] = wm.stdout.strip()
assert WMMA_INC.exists(), f"rocWMMA headers missing at {WMMA_INC}"

BUILD.mkdir(parents=True, exist_ok=True)
DEVLIB = SDK / "lib/llvm/amdgcn/bitcode"
assert DEVLIB.exists(), f"device bitcode missing at {DEVLIB}"
INC_EXTRA = Path.home() / "qir/a7_fa2/inc_extra"
assert (INC_EXTRA / "thrust").exists(), f"thrust headers missing at {INC_EXTRA}"
CCCL_COMPAT = REPO / "missions" / "QIR-A7-FA2" / "compatibility_patches" / "fa05_build_compat" / "cccl_compat_macros.h"
t0 = time.time()
ext = torch.utils.cpp_extension.load(
    name="flash_attn_wmma",
    sources=[str(SRC / "host.cpp"), str(SRC / "kernel_bf16.cu"), str(SRC / "kernel_fp16.cu")],
    extra_cuda_cflags=[
        f"--rocm-device-lib-path={DEVLIB}",
        # torch cpp_extension defines __HIP_NO_HALF_* (disabling float->__half
        # conversions rocWMMA relies on); our flags come after, so -U restores
        # the semantics the implementation's own build uses (same pattern as
        # flash-attention setup.py's -U__CUDA_NO_HALF_* on the CUDA side).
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
    # NOTE: no arch defines on the host pass — rocWMMA's ARCH_HOST path enables
    # both BLOCK_DIMs; forcing GFX1100 there trips the gfx11 block-size assert.
    # The device pass (offload-arch=gfx1100) carries the implementation's flags.
    extra_cflags=[],
    build_directory=str(BUILD), verbose=True)
OUT["build_s"] = round(time.time() - t0, 1)
OUT["build"] = "OK"

# ---------- smoke on frozen workpoint BDU1024 (product layout (B,N,H*D)) ----------
dev = "cuda"
wp = "BDU1024"
q, k, v, (B, H, D, Q, KV) = materialize(wp)
q, k, v = q.to(dev), k.to(dev), v.to(dev)
scale = D ** -0.5

def run_fa05():
    B, Nq, HD = q.shape
    ret = ext.forward(q.view(B, Nq, H, D), k.view(B, -1, H, D), v.view(B, -1, H, D),
                      64, 128, False, scale, True)
    return ret[0].reshape(B, Nq, HD)

t0 = time.time()
o1 = run_fa05()
torch.cuda.synchronize()
OUT["first_run_s"] = round(time.time() - t0, 2)
OUT["out_dtype"] = str(o1.dtype); OUT["out_shape"] = list(o1.shape)
o2 = run_fa05(); torch.cuda.synchronize()
OUT["deterministic_bitwise"] = bool((o1.view(torch.int16) == o2.view(torch.int16)).all().item())

qh = q.view(1, Q, H, D).permute(0, 2, 1, 3)
kh = k.view(1, KV, H, D).permute(0, 2, 1, 3)
vh = v.view(1, KV, H, D).permute(0, 2, 1, 3)
ref = fp32_ref_chunked(qh, kh, vh)                     # (1,H,Q,D) fp32
oh = o1.view(1, Q, H, D).permute(0, 2, 1, 3).float()
d = oh - ref
OUT["rel_l2"] = float(d.norm() / ref.norm())
OUT["max_abs"] = float(d.abs().max())
OUT["cosine"] = float(torch.nn.functional.cosine_similarity(
    oh.flatten().unsqueeze(0), ref.flatten().unsqueeze(0)))
OUT["nan_inf"] = int((~torch.isfinite(o1)).sum())
del ref, d
torch.cuda.empty_cache()

samples = bench(run_fa05, warmup=10, iters=30)
OUT["timing_ms_bdu_operator"] = stats(samples)
OUT["free_mib_end"] = free_mib()
OUT["ts_end"] = ts()
print(json.dumps(OUT, indent=1, ensure_ascii=False))
