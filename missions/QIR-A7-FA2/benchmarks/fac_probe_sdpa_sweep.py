#!/usr/bin/env python3
"""FAC04 sweep — FA03/FA04: which SDPA-flash configs actually execute on gfx1100?

Sweeps small configs (dtype x D x causal x L==S/L!=S) under forced
FLASH_ATTENTION; classifies failure (InvalidImage = missing code object vs
other). Also records torch build config hints + /opt/rocm aotriton presence.
FA library preference from env: TORCH_ROCM_FA_PREFER_CK=1 -> CK probe.
"""
from __future__ import annotations
import json, os, subprocess, sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

OUT = {"probe": "fa_sweep_ck" if os.environ.get("TORCH_ROCM_FA_PREFER_CK") == "1" else "fa_sweep_aotriton"}
try:
    OUT["preferred_rocm_fa_library"] = str(torch.backends.cuda.preferred_rocm_fa_library())
except Exception as e:  # noqa: BLE001
    OUT["preferred_rocm_fa_library"] = f"UNAVAILABLE: {e}"[:200]

cfg = torch.__config__.show()
OUT["build_flags"] = {k: (k in cfg) for k in
                      ("USE_FLASH_ATTENTION", "AOTRITON", "USE_ROCM", "USE_FBGEMM")}
OUT["rocm_aotriton_libs"] = [p.name for p in Path("/opt/rocm/lib").glob("*aotriton*")] if Path("/opt/rocm/lib").exists() else []

dev = "cuda"
g = torch.Generator(device="cpu").manual_seed(7)
results = []
for dt in (torch.bfloat16, torch.float16):
    for D in (64, 128):
        for (L, S) in ((256, 256), (257, 383)):   # equal and unequal L!=S incl. odd tails
            for causal in (False, True):
                q = torch.randn(1, 4, L, D, generator=g).to(dt).to(dev)
                k = torch.randn(1, 4, S, D, generator=g).to(dt).to(dev)
                v = torch.randn(1, 4, S, D, generator=g).to(dt).to(dev)
                rec = {"dtype": str(dt).split(".")[-1], "D": D, "L": L, "S": S, "causal": causal}
                try:
                    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                        o = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
                    torch.cuda.synchronize()
                    # quick numeric sanity vs math on this small case
                    with sdpa_kernel([SDPBackend.MATH]):
                        r = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)
                    rec["status"] = "OK"
                    rec["rel_l2_vs_mathfp32"] = float((o.float() - r).norm() / r.norm())
                except Exception as e:  # noqa: BLE001
                    msg = f"{type(e).__name__}: {e}"
                    rec["status"] = "INVALID_IMAGE" if "image is invalid" in msg else \
                                    ("NO_KERNEL" if "No available kernel" in msg or "not supported" in msg.lower() else "FAIL")
                    rec["err"] = msg[:220]
                results.append(rec)
                print(json.dumps(rec), flush=True)
                torch.cuda.empty_cache()
OUT["sweep"] = results
ok = [r for r in results if r["status"] == "OK"]
OUT["summary"] = {"total": len(results), "ok": len(ok)}
print(json.dumps(OUT, indent=1, ensure_ascii=False))
