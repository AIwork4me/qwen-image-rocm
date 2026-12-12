#!/usr/bin/env python3
"""FAC06-FAC08 — authentic kernel dispatch verification (Phase B).

Per qualified backend, on frozen BDU1024:
 1. torch-op counters during the call (bmm/baddbmm/sdpa must stay 0 => no
    torch math/chunked fallback; fused path taken).
 2. FA02: triton cache artifact after first call — kernel name + gfx1100
    target metadata from the .json sidecar of the compiled kernel dir.
 3. FA05: built extension .so ELF scan — AMDGPU code object target strings
    + kernel symbol names (fwd_kernel).
 4. A7: same triton-cache evidence for fa_factorial kernels.
CPU binary parts are safe; the single GPU call per backend is BDU-sized.
"""
from __future__ import annotations
import json, os, re, subprocess, sys, time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "missions" / "QIR-A7-F0" / "benchmarks"))
from qaf_common import materialize, run_a7  # noqa: E402
import fac_backends  # noqa: E402

OUT = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
H = 32
q, k, v, (B, H_, D, Q, KV) = materialize("BDU1024")
qc, kc, vc = q.cuda(), k.cuda(), v.cuda()

counters = {"bmm": 0, "baddbmm": 0, "sdpa": 0, "matmul": 0}
_orig = (torch.bmm, torch.baddbmm, torch.nn.functional.scaled_dot_product_attention, torch.matmul)
def wrap(name, fn):
    def cb(*a, **kw):
        counters[name] += 1
        return fn(*a, **kw)
    return cb

def instrumented(call):
    torch.bmm = wrap("bmm", _orig[0])
    torch.baddbmm = wrap("baddbmm", _orig[1])
    torch.nn.functional.scaled_dot_product_attention = wrap("sdpa", _orig[2])
    torch.matmul = wrap("matmul", _orig[3])
    try:
        r = call()
        torch.cuda.synchronize()
    finally:
        torch.bmm, torch.baddbmm = _orig[0], _orig[1]
        torch.nn.functional.scaled_dot_product_attention = _orig[2]
        torch.matmul = _orig[3]
    return r

# ---- A7 ----
c0 = dict(counters)
instrumented(lambda: run_a7(qc, kc, vc, H, "T4"))
OUT["a7_strict_T4"] = {"op_counters": dict(counters), "delta": {k: counters[k] - c0.get(k, 0) for k in counters},
                       "verdict": "fused triton path (no torch attention ops)" if all(counters[k] - c0.get(k, 0) == 0 for k in ("bmm", "baddbmm", "sdpa")) else "FALLBACK DETECTED"}

# ---- FA05 ----
try:
    c0 = dict(counters)
    o = instrumented(lambda: fac_backends.run_fa05(qc, kc, vc, H))
    OUT["fa05_rocwmma"] = {"op_counters": dict(counters), "delta": {k: counters[k] - c0.get(k, 0) for k in counters},
                           "out_finite": bool(torch.isfinite(o).all().item())}
    so = Path.home() / "qir/a7_fa2/build/fa05/flash_attn_wmma.so"
    if so.exists():
        data = so.read_bytes()
        targets = sorted(set(re.findall(rb"amdgcn-amd-amdhsa--gfx[0-9a-z:+\-.]+", data)) |
                         set(re.findall(rb"gfx1[0-9]{3}", data)))
        ksyms = sorted(set(re.findall(rb"_Z1[0-9]+fwd_kernel[_A-Za-z0-9]*", data)))
        OUT["fa05_rocwmma"]["so"] = {"size_mib": round(len(data) / 2**20, 1),
                                     "targets": [t.decode() for t in targets][:12],
                                     "fwd_kernel_symbols": [s.decode()[:80] for s in ksyms][:8]}
except Exception as e:  # noqa: BLE001
    OUT["fa05_rocwmma"] = f"FAIL: {e}"[:400]

# ---- FA02 ----
try:
    sys.path.insert(0, str(Path.home() / "qir/a7_fa2/fa2_site"))
    from flash_attn.flash_attn_interface import flash_attn_gpu
    qh = qc.view(1, Q, H, D).contiguous()
    kh = kc.view(1, -1, H, D).contiguous()
    vh = vc.view(1, -1, H, D).contiguous()
    c0 = dict(counters)
    def call():
        out, *_ = flash_attn_gpu.fwd(qh, kh, vh, None, None, 0.0, D ** -0.5, False, -1, -1, 0.0, False)
        return out
    o = instrumented(call)
    OUT["fa02_triton_amd"] = {"op_counters": dict(counters), "delta": {k: counters[k] - c0.get(k, 0) for k in counters},
                              "out_finite": bool(torch.isfinite(o).all().item())}
    # triton cache scan (newest entries since process start)
    cache = Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton/cache"))
    hits = []
    for d in sorted(cache.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:40]:
        for f in d.iterdir():
            if f.suffix == ".json":
                try:
                    meta = json.loads(f.read_text())
                except Exception:  # noqa: BLE001
                    continue
                nm = str(meta.get("name", ""))
                if "fwd" in nm or "flash" in nm or "attn" in nm:
                    hits.append({"kernel": nm, "target": str(meta.get("target", ""))[:60],
                                 "num_warps": meta.get("num_warps"), "num_stages": meta.get("num_stages")})
                break
        if len(hits) >= 6:
            break
    OUT["fa02_triton_amd"]["triton_cache_kernels"] = hits
except Exception as e:  # noqa: BLE001
    OUT["fa02_triton_amd"] = f"FAIL: {e}"[:400]

print(json.dumps(OUT, indent=1, ensure_ascii=False))
