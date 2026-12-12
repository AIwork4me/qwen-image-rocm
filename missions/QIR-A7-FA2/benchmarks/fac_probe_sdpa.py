#!/usr/bin/env python3
"""FAC04/FAC06 — FA03/FA04 bring-up probe: PyTorch ROCm Flash SDPA on gfx1100.

Zero-install candidate: uses ONLY the already-installed torch ROCm wheel.
Part A (CPU): binary audit — aotriton/ck assets in torch/lib, gfx1100 code objects.
Part B (GPU): forced FLASH_ATTENTION SDPA on frozen workpoint BDU1024 (bf16,
non-causal, L!=S), correctness vs fp32 chunked reference, 30-iter timing with
per-call sync (E0037 discipline), determinism re-run.
FA library preference selected by env: TORCH_ROCM_FA_PREFER_CK=1 -> FA04 probe.
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "missions" / "QIR-A7-F0" / "benchmarks"))
from qaf_common import materialize, fp32_ref_chunked, bench, stats, free_mib, ts  # noqa: E402

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

OUT = {}
PREFER = os.environ.get("TORCH_ROCM_FA_PREFER_CK", "0")
OUT["probe"] = "fa03_sdpa" if PREFER != "1" else "fa04_sdpa_ck_pref"

# ---------- Part A: CPU binary audit ----------
tl = Path(torch.__file__).parent / "lib"
libs = sorted(p.name for p in tl.iterdir()
              if any(s in p.name.lower() for s in ("aotriton", "flash", "ck", "rtgen")))
OUT["torch_lib_candidates"] = libs
audit = {}
for name in libs:
    p = tl / name
    hits = {}
    try:
        st = subprocess.run(["strings", "-a", str(p)], capture_output=True, text=True, timeout=120)
        lines = st.stdout.splitlines()
        for key in ("gfx1100", "gfx110", "gfx90a", "gfx942", "gfx950", "aotriton", "flash_fwd",
                    "fmha", "ck_tile"):
            n = sum(1 for l in lines if key in l.lower())
            if n:
                hits[key] = n
    except Exception as e:  # noqa: BLE001
        hits["error"] = str(e)[:200]
    audit[name] = hits
OUT["lib_string_audit"] = audit
try:
    OUT["preferred_rocm_fa_library"] = str(torch.backends.cuda.preferred_rocm_fa_library())
except Exception as e:  # noqa: BLE001
    OUT["preferred_rocm_fa_library"] = f"UNAVAILABLE: {e}"[:300]
OUT["flash_sdp_enabled"] = torch.backends.cuda.flash_sdp_enabled()
OUT["mem_efficient_sdp_enabled"] = torch.backends.cuda.mem_efficient_sdp_enabled()

# ---------- Part B: GPU ----------
assert torch.cuda.is_available(), "no CUDA/HIP device"
dev = torch.device("cuda")
OUT["device"] = torch.cuda.get_device_name(0)

wp = "BDU1024"
q, k, v, (B, H, D, Q, KV) = materialize(wp)
qh = q.view(1, Q, H, D).permute(0, 2, 1, 3).contiguous().to(dev)
kh = k.view(1, KV, H, D).permute(0, 2, 1, 3).contiguous().to(dev)
vh = v.view(1, KV, H, D).permute(0, 2, 1, 3).contiguous().to(dev)
OUT["shape"] = {"B": B, "H": H, "D": D, "Q": Q, "KV": KV, "dtype": "bf16", "causal": False}

# can-use introspection (torch >= 2.6 style), best effort
try:
    from torch.nn.attention import SDPParams
    ok, reason = torch.backends.cuda.can_use_flash_attention(
        qh, SDPParams(qh, kh, vh, None, 0.0, False, False))
    OUT["can_use_flash_attention"] = {"ok": bool(ok), "reason": str(reason)[:400]}
except Exception as e:  # noqa: BLE001
    OUT["can_use_flash_attention"] = f"UNAVAILABLE: {e}"[:300]

def run_flash():
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        return F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)

t0 = time.time()
try:
    o1 = run_flash()
    torch.cuda.synchronize()
    OUT["flash_run"] = "OK"
    OUT["first_call_s"] = round(time.time() - t0, 3)
    OUT["out_dtype"] = str(o1.dtype)
    OUT["out_shape"] = list(o1.shape)
    # determinism
    o2 = run_flash()
    torch.cuda.synchronize()
    OUT["deterministic_bitwise"] = bool((o1.view(torch.int16) == o2.view(torch.int16)).all().item())
    # correctness vs fp32 chunked reference (GPU, memory-bounded)
    ref = fp32_ref_chunked(qh, kh, vh)
    d32 = o1.float() - ref
    OUT["rel_l2"] = float(d32.norm() / ref.norm())
    OUT["max_abs"] = float(d32.abs().max())
    OUT["cosine"] = float(F.cosine_similarity(o1.float().flatten().unsqueeze(0),
                                              ref.flatten().unsqueeze(0)))
    OUT["nan_inf"] = int((~torch.isfinite(o1)).sum())
    # timing (operator level, head layout in/out)
    samples = bench(run_flash, warmup=10, iters=30)
    OUT["timing_ms"] = stats(samples)
    # L != S + a second workpoint smoke (UPL) to check longer-seq support
    q2, k2, v2, _ = materialize("UPL1920")
    Q2, KV2 = q2.shape[1], k2.shape[1]
    q2h = q2.view(1, Q2, H, D).permute(0, 2, 1, 3).contiguous().to(dev)
    k2h = k2.view(1, KV2, H, D).permute(0, 2, 1, 3).contiguous().to(dev)
    v2h = v2.view(1, KV2, H, D).permute(0, 2, 1, 3).contiguous().to(dev)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        o_u = F.scaled_dot_product_attention(q2h, k2h, v2h, is_causal=False)
    torch.cuda.synchronize()
    ref2 = fp32_ref_chunked(q2h, k2h, v2h)
    d2 = o_u.float() - ref2
    OUT["upl_smoke"] = {"rel_l2": float(d2.norm() / ref2.norm()),
                        "max_abs": float(d2.abs().max()), "nan_inf": int((~torch.isfinite(o_u)).sum())}
    del ref, ref2, o1, o2, o_u, d32, d2, q2h, k2h, v2h
    torch.cuda.empty_cache()
except Exception as e:  # noqa: BLE001
    OUT["flash_run"] = f"FAIL: {type(e).__name__}: {e}"[:800]
OUT["free_mib_end"] = free_mib()
OUT["ts"] = ts()
print(json.dumps(OUT, indent=1, ensure_ascii=False))
