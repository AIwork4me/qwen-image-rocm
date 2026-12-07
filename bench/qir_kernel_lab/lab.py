"""Correctness-first gfx1100 INT8 WMMA GEMM lab (L0-L2 + mutation tests)."""

from __future__ import annotations

import ctypes
import json
import statistics
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIB = ROOT / "kernels" / "rdna3" / "libqirgemm.so"


def load_lib(path=None):
    lib = ctypes.CDLL(str(path or DEFAULT_LIB))
    lib.qir_gemm_launch.restype = ctypes.c_int
    lib.qir_gemm_launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    lib.qir_cfg_occupancy.restype = ctypes.c_int
    lib.qir_cfg_occupancy.argtypes = [ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 3
    lib.qir_cfg_name.restype = ctypes.c_char_p
    lib.qir_cfg_name.argtypes = [ctypes.c_int]
    lib.qir_num_cfgs.restype = ctypes.c_int
    lib.qir_last_error.restype = ctypes.c_int
    return lib


def capability(lib=None):
    lib = lib or load_lib()
    import comfy_kitchen.backends.hip as hip

    p = torch.cuda.get_device_properties(0)
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "gfx": p.gcnArchName,
        "vram_bytes": int(p.total_memory),
        "wgps": int(p.multi_processor_count),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "comfy_kitchen_hip": hip.is_available(),
        "wmma": hip.has_wmma(),
        "num_cfgs": lib.qir_num_cfgs(),
        "cfgs": [],
    }
    for i in range(lib.qir_num_cfgs()):
        b, v, lds = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        rc = lib.qir_cfg_occupancy(i, ctypes.byref(b), ctypes.byref(v), ctypes.byref(lds))
        out["cfgs"].append(
            {
                "cfg": i,
                "name": lib.qir_cfg_name(i).decode(),
                "rc": rc,
                "blocks": b.value,
                "vgpr": v.value,
                "lds": lds.value,
            }
        )
    return out


def _launch(lib, a, w, out, sa, sb, m, n, k, cfg, stream):
    return lib.qir_gemm_launch(
        a.data_ptr(),
        w.data_ptr(),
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


def integer_reference(a, w, rows, cols):
    ai = a[rows].cpu().long()
    bi = w[cols].cpu().long()
    return ai @ bi.T


def verify(lib, cfg, m=4148, n=4096, k=4096, seed=7, repeats=3):
    from comfy_kitchen.backends import hip

    torch.manual_seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randint(-128, 127, (m, k), dtype=torch.int8, device="cuda", generator=g)
    w = torch.randint(-128, 127, (n, k), dtype=torch.int8, device="cuda", generator=g)
    sa = torch.rand(m, device="cuda", generator=g) * 0.02 + 1e-3
    sb = torch.rand(n, device="cuda", generator=g) * 0.02 + 1e-3
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    lib.qir_last_error()
    rc = _launch(lib, a, w, out, sa, sb, m, n, k, cfg, stream)
    torch.cuda.synchronize()
    err = lib.qir_last_error()
    if rc or err:
        return {
            "cfg": cfg,
            "name": lib.qir_cfg_name(cfg).decode(),
            "launch_ok": False,
            "rc": rc,
            "hip": err,
            "pass": False,
        }
    rows = sorted({0, 1, 31, 32, 127, 128, 255, 4095, 4096, m - 2, m - 1})
    cols = sorted({0, 1, 63, 127, 128, 255, 4095, n - 1})
    ref = integer_reference(a, w, rows, cols)
    exp = (
        (ref.float() * sa[rows].cpu()[:, None] * sb[cols].cpu()[None, :]).to(torch.bfloat16).cuda()
    )
    got = out[rows][:, cols]
    exact = torch.equal(got, exp)
    # integer accumulation must be within int32 for these K/values
    int32_ok = bool((ref.abs() < 2**31 - 1).all())
    # baseline bitwise check on the full tensor
    base = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    hip._C.int8_gemm(a, w, base, sa, sb, 1, None, m, n, k, 2, stream)
    torch.cuda.synchronize()
    bitwise = torch.equal(out, base)
    md = (out.float() - base.float()).abs().max().item()
    # repeated-run stability
    stable = True
    for _ in range(repeats - 1):
        o2 = torch.empty_like(out)
        _launch(lib, a, w, o2, sa, sb, m, n, k, cfg, stream)
        torch.cuda.synchronize()
        if not torch.equal(o2, out):
            stable = False
            break
    return {
        "cfg": cfg,
        "name": lib.qir_cfg_name(cfg).decode(),
        "launch_ok": True,
        "integer_reference_exact": exact,
        "int32_range_ok": int32_ok,
        "baseline_bitwise": bitwise,
        "max_diff_vs_baseline": md,
        "repeat_stable": stable,
        "pass": bool(exact and int32_ok and bitwise and stable),
    }


def bench(lib, cfg, m=4096, n=24576, k=4096, iters=30, warmup=10):
    torch.manual_seed(3)
    g = torch.Generator(device="cuda").manual_seed(3)
    a = torch.randint(-128, 127, (m, k), dtype=torch.int8, device="cuda", generator=g)
    w = torch.randint(-128, 127, (n, k), dtype=torch.int8, device="cuda", generator=g)
    sa = torch.rand(m, device="cuda", generator=g) * 0.02 + 1e-3
    sb = torch.rand(n, device="cuda", generator=g) * 0.02 + 1e-3
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    for _ in range(warmup):
        _launch(lib, a, w, out, sa, sb, m, n, k, cfg, stream)
    torch.cuda.synchronize()
    evs = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(iters)]
    for e0, e1 in evs:
        e0.record()
        _launch(lib, a, w, out, sa, sb, m, n, k, cfg, stream)
        e1.record()
    torch.cuda.synchronize()
    ts = sorted(e0.elapsed_time(e1) for e0, e1 in evs)
    med = statistics.median(ts)
    return {
        "cfg": cfg,
        "name": lib.qir_cfg_name(cfg).decode(),
        "median_ms": med,
        "min_ms": ts[0],
        "max_ms": ts[-1],
        "tops": 2 * m * n * k / (med / 1000) / 1e12,
        "m": m,
        "n": n,
        "k": k,
    }


def autotune(lib, shape, candidates, mutations=(40, 41, 42, 43)):
    checks = []
    for c in candidates:
        r = verify(lib, c)
        checks.append(r)
        print("verify", json.dumps(r), flush=True)
    good = [c for c in candidates if next(x for x in checks if x["cfg"] == c)["pass"]]
    muts = []
    for c in mutations:
        # a mutant must be rejected at least once in 5 repetitions/one launch
        r = verify(lib, c, repeats=5)
        muts.append(r)
        print("mutant", json.dumps(r), flush=True)
    ranks = sorted((bench(lib, c) for c in good), key=lambda r: r["median_ms"])
    for r in ranks:
        print("rank", json.dumps(r), flush=True)
    return {
        "shape": shape,
        "candidates": checks,
        "mutation_tests": muts,
        "qualified": good,
        "ranking": ranks,
        "winner": ranks[0]["cfg"] if ranks else None,
        "mutations_all_rejected": all(not m.get("pass") for m in muts),
    }
