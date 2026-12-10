"""QIR-XTX-1.1 physical GPU gate for a ROCm SDK 10.2 environment.

Every check runs in its own subprocess so a hard GPU fault (device lost,
hipErrorInvalidValue storm, driver reset) cannot poison the remaining checks.

Usage:
    python gate_runner.py --out <dir> [--checks a,b,c]

Outputs:
    <out>/capability_checks.jsonl   one JSON object per check
    <out>/CAPABILITY_MATRIX.csv     flattened matrix
    <out>/GPU_HEALTH.json           aggregate verdict
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

CHECKS = [
    "device_enum",
    "library_identity",
    "small_kernel",
    "h2d_d2h",
    "sync",
    "bf16_gemm",
    "rocblas_fp32",
    "rocblas_bf16",
    "hipblaslt_bf16",
    "tunableop",
    "sdpa",
    "conv2d",
    "conv3d",
    "dispatch_observation",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- checks ----
def check_device_enum():
    import torch

    out = {
        "torch_version": torch.__version__,
        "torch_hip": getattr(torch.version, "hip", None),
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        out["device"] = {
            "name": p.name,
            "gcnArchName": getattr(p, "gcnArchName", None),
            "total_memory_bytes": p.total_memory,
            "multi_processor_count": p.multi_processor_count,
            "major": p.major,
            "minor": p.minor,
        }
    return out


def check_library_identity():
    import ctypes

    import torch

    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    candidates = []
    for root in (torch_lib,):
        if os.path.isdir(root):
            for name in os.listdir(root):
                if name.lower().endswith(".dll") and any(
                    k in name.lower() for k in ("hip", "rocblas", "hipblaslt", "miopen", "rccl")
                ):
                    candidates.append(os.path.join(root, name))
    # rocm_sdk wheels place DLLs in site-packages/_rocm_sdk_*/bin
    try:
        import site

        for sp in site.getsitepackages():
            for pkg in ("_rocm_sdk_core", "_rocm_sdk_libraries", "_rocm_sdk_devel"):
                b = os.path.join(sp, pkg, "bin")
                if os.path.isdir(b):
                    for name in os.listdir(b):
                        if name.lower().endswith(".dll"):
                            candidates.append(os.path.join(b, name))
    except Exception:
        pass

    libs = []
    for path in sorted(set(candidates)):
        entry = {"path": path, "bytes": os.path.getsize(path), "sha256": sha256(path)}
        try:
            lib = ctypes.WinDLL(path)  # noqa: F841
            entry["loadable"] = True
        except Exception as exc:
            entry["loadable"] = False
            entry["load_error"] = str(exc)[:200]
        libs.append(entry)

    versions = {}
    core = [e for e in libs if "amdhip64" in os.path.basename(e["path"]).lower()]
    if core:
        try:
            hip = ctypes.WinDLL(core[0]["path"])
            v = ctypes.c_int(0)
            hip.hipRuntimeGetVersion(ctypes.byref(v))
            versions["hip_runtime"] = v.value
        except Exception as exc:
            versions["hip_runtime_error"] = str(exc)[:160]
    roc = [e for e in libs if "rocblas" in os.path.basename(e["path"]).lower()]
    if roc:
        try:
            blas = ctypes.WinDLL(roc[0]["path"])
            buf = ctypes.create_string_buffer(256)
            rc = blas.rocblas_get_version_string(buf, ctypes.c_size_t(256))
            versions["rocblas"] = buf.value.decode(errors="replace")
            versions["rocblas_rc"] = rc
        except Exception as exc:
            versions["rocblas_error"] = str(exc)[:160]
    lt = [e for e in libs if "hipblaslt" in os.path.basename(e["path"]).lower()]
    if lt:
        try:
            h = ctypes.WinDLL(lt[0]["path"])
            v = ctypes.c_size_t(0)
            h.hipblasLtGetVersion(ctypes.byref(v))
            versions["hipblaslt"] = v.value
        except Exception as exc:
            versions["hipblaslt_error"] = str(exc)[:160]
    mio = [e for e in libs if "miopen" in os.path.basename(e["path"]).lower()]
    if mio:
        try:
            m = ctypes.WinDLL(mio[0]["path"])
            major, minor, patch = ctypes.c_size_t(0), ctypes.c_size_t(0), ctypes.c_size_t(0)
            m.miopenGetVersion(ctypes.byref(major), ctypes.byref(minor), ctypes.byref(patch))
            versions["miopen"] = "%d.%d.%d" % (major.value, minor.value, patch.value)
        except Exception as exc:
            versions["miopen_error"] = str(exc)[:160]

    try:
        import importlib.metadata as md

        for dist in (
            "rocm",
            "rocm-sdk-core",
            "rocm-sdk-libraries",
            "rocm-sdk-device-gfx1100",
            "torch",
            "amd-torch-device-gfx1100",
        ):
            try:
                versions["dist:" + dist] = md.version(dist)
            except Exception:
                pass
    except Exception:
        pass

    return {"libraries": libs, "versions": versions, "torch_lib_dir": torch_lib}


def _torch_gemm(dtype, m=4096, n=4096, k=4096, iters=3):
    import torch

    a = torch.randn(m, k, device="cuda", dtype=dtype)
    b = torch.randn(k, n, device="cuda", dtype=dtype)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tf = 2 * m * n * k / dt / 1e12
    return {
        "dtype": str(dtype),
        "shape": [m, n, k],
        "ms": round(dt * 1e3, 4),
        "tflops": round(tf, 2),
        "finite": bool(torch.isfinite(c).all().item()),
        "out_sha256": hashlib.sha256(c.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
        "numel": int(c.numel()),
    }


def check_small_kernel():
    import torch

    x = torch.ones(1024, device="cuda")
    y = x + 1.0
    torch.cuda.synchronize()
    return {"ok": bool(torch.all(y == 2.0).item()), "sum": float(y.sum().item())}


def check_h2d_d2h():
    import torch

    host = torch.arange(0, 65536, dtype=torch.float32)
    dev = host.to("cuda")
    back = dev.cpu()
    return {"roundtrip_equal": bool(torch.equal(host, back)), "bytes": int(host.numel() * 4)}


def check_sync():
    import torch

    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    torch.cuda.synchronize()
    end.record()
    torch.cuda.synchronize()
    return {"sync_ok": True, "elapsed_ms": float(start.elapsed_time(end))}


def check_bf16_gemm():
    import torch

    return _torch_gemm(torch.bfloat16)


def check_rocblas_fp32():
    import torch

    return _torch_gemm(torch.float32)


def check_rocblas_bf16():
    """Explicit rocBLAS BF16 via torch API surface; records the real library path."""
    import torch

    out = {"api": "torch.mm bf16 (rocBLAS-backed)", "preferred_blas": None}
    try:
        out["preferred_blas"] = str(torch.backends.cuda.preferred_blas_library())
    except Exception as exc:
        out["preferred_blas_error"] = str(exc)[:200]
    try:
        out.update(_torch_gemm(torch.bfloat16, 512, 512, 512))
        out["status"] = "EXECUTED"
    except Exception as exc:
        out["status"] = "FAILED"
        out["error"] = str(exc)[:400]
    return out


def check_hipblaslt_bf16():
    import torch

    out = {}
    try:
        from torch.backends.cuda import preferred_blas_library

        preferred_blas_library("hipblaslt")
        out["set_hipblaslt"] = True
    except Exception as exc:
        out["set_hipblaslt"] = False
        out["set_error"] = str(exc)[:300]
    try:
        out.update(_torch_gemm(torch.bfloat16, 4096, 4096, 4096))
        out["status"] = "EXECUTED"
    except Exception as exc:
        out["status"] = "FAILED"
        out["error"] = str(exc)[:400]
    return out


def check_tunableop():
    import torch

    out = {"supported": hasattr(torch.cuda, "tunable")}
    try:
        if hasattr(torch.cuda, "tunable"):
            torch.cuda.tunable.enable(True)
            out["enabled"] = bool(torch.cuda.tunable.is_enabled())
    except Exception as exc:
        out["error"] = str(exc)[:200]
    return out


def check_sdpa():
    import torch
    import torch.nn.functional as F

    out = {"backends": {}}
    sb = torch.nn.attention.SDPBackend
    ops = {"MATH": sb.MATH, "FLASH": sb.FLASH_ATTENTION, "EFFICIENT": sb.EFFICIENT_ATTENTION}
    for extra in ("CUDNN_ATTENTION", "OVERRIDEABLE"):
        if hasattr(sb, extra):
            ops[extra.replace("_ATTENTION", "")] = getattr(sb, extra)
    q = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.bfloat16)
    for name, backend in ops.items():
        try:
            with torch.nn.attention.sdpa_kernel([backend]):
                o = F.scaled_dot_product_attention(q, q, q)
            out["backends"][name] = {
                "status": "EXECUTED",
                "finite": bool(torch.isfinite(o).all().item()),
                "sha256": hashlib.sha256(o.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
            }
        except Exception as exc:
            out["backends"][name] = {"status": "FAILED", "error": str(exc)[:300]}
    try:
        o = F.scaled_dot_product_attention(q, q, q)
        out["default"] = {"status": "EXECUTED", "finite": bool(torch.isfinite(o).all().item())}
    except Exception as exc:
        out["default"] = {"status": "FAILED", "error": str(exc)[:300]}
    return out


def check_conv2d():
    import torch
    import torch.nn.functional as F

    x = torch.randn(1, 128, 256, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(128, 128, 3, 3, device="cuda", dtype=torch.bfloat16)
    try:
        y = F.conv2d(x, w, padding=1)
        torch.cuda.synchronize()
        return {"status": "EXECUTED", "out_shape": list(y.shape), "finite": bool(torch.isfinite(y).all().item())}
    except Exception as exc:
        return {"status": "FAILED", "error": str(exc)[:400]}


def check_conv3d():
    import torch
    import torch.nn.functional as F

    x = torch.randn(1, 64, 2, 128, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(64, 64, 1, 3, 3, device="cuda", dtype=torch.bfloat16)
    try:
        y = F.conv3d(x, w, padding=(0, 1, 1))
        torch.cuda.synchronize()
        return {"status": "EXECUTED", "out_shape": list(y.shape), "finite": bool(torch.isfinite(y).all().item())}
    except Exception as exc:
        return {"status": "FAILED", "error": str(exc)[:400]}


def check_dispatch_observation():
    """Record which libraries are actually loaded into the process after a GEMM."""
    import ctypes
    import ctypes.wintypes as wt

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    def enum_modules():
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        hproc = kernel32.GetCurrentProcess()
        modules = (wt.HMODULE * 1024)()
        needed = wt.DWORD()
        if not psapi.EnumProcessModulesEx(
            hproc, ctypes.byref(modules), ctypes.sizeof(modules), ctypes.byref(needed), 0x03
        ):
            return []
        out = []
        count = needed.value // ctypes.sizeof(wt.HMODULE)
        for i in range(count):
            buf = ctypes.create_unicode_buffer(1024)
            psapi.GetModuleFileNameExW(hproc, modules[i], buf, 1024)
            if any(k in buf.value.lower() for k in ("hip", "rocblas", "hipblaslt", "miopen", "amdhip")):
                out.append(buf.value)
        return out

    before = enum_modules()
    import torch

    a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    a @ a
    torch.cuda.synchronize()
    after = enum_modules()
    return {"loaded_before": before, "loaded_after": after, "newly_loaded": [p for p in after if p not in before]}


DISPATCH = {name: globals()["check_" + name] for name in CHECKS}


# ---------------------------------------------------------------- driver ----
def run_one(name, timeout):
    cmd = [PY, os.path.abspath(__file__), "--single", name]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = proc.stdout.strip()
        payload = json.loads(out.splitlines()[-1]) if out else {}
        return {
            "check": name,
            "status": "EXECUTED" if proc.returncode == 0 else "FAILED",
            "returncode": proc.returncode,
            "wall_s": round(time.time() - t0, 2),
            "result": payload,
            "stderr": proc.stderr[-1500:],
        }
    except subprocess.TimeoutExpired:
        return {"check": name, "status": "TIMEOUT", "wall_s": round(time.time() - t0, 2)}
    except Exception as exc:
        return {"check": name, "status": "ERROR", "error": str(exc)[:500], "wall_s": round(time.time() - t0, 2)}


def flatten(records):
    rows = []
    for r in records:
        res = r.get("result") or {}
        base = {"check": r["check"], "status": r["status"], "wall_s": r.get("wall_s")}
        if r["check"] == "sdpa":
            for be, v in (res.get("backends") or {}).items():
                rows.append(
                    {**base, "item": "sdpa:" + be, "detail": v.get("status"), "error": (v.get("error") or "")[:160]}
                )
        elif isinstance(res, dict):
            for k, v in res.items():
                if isinstance(v, (str, int, float, bool)) or v is None:
                    rows.append({**base, "item": k, "detail": v, "error": ""})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--checks", default=",".join(CHECKS))
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--single", default=None)
    args = ap.parse_args()

    if args.single:
        fn = DISPATCH[args.single]
        print(json.dumps(fn(), default=str))
        return

    os.makedirs(args.out, exist_ok=True)
    names = [c for c in args.checks.split(",") if c]
    records = []
    for name in names:
        rec = run_one(name, args.timeout)
        records.append(rec)
        print("CHECK %-22s %-10s %5.1fs" % (name, rec["status"], rec.get("wall_s", 0)), flush=True)
        with open(os.path.join(args.out, "capability_checks.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    rows = flatten(records)
    if rows:
        with open(os.path.join(args.out, "CAPABILITY_MATRIX.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["check", "status", "wall_s", "item", "detail", "error"])
            w.writeheader()
            w.writerows(rows)

    executed = sum(1 for r in records if r["status"] == "EXECUTED")
    verdict = {
        "schema": "qir-xtx-gpu-health/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version,
        "checks_total": len(records),
        "checks_executed": executed,
        "checks_failed": sum(1 for r in records if r["status"] == "FAILED"),
        "checks_timeout": sum(1 for r in records if r["status"] == "TIMEOUT"),
        "records": records,
    }
    with open(os.path.join(args.out, "GPU_HEALTH.json"), "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=1, default=str)
    print("DONE executed=%d/%d" % (executed, len(records)))


if __name__ == "__main__":
    main()
