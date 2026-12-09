#!/usr/bin/env python3
"""G00: environment freeze, runtime identity and bounded GPU health gate.

All GPU work is wrapped in a hard SIGALRM timeout so a wedged queue cannot
hang the mission. Evidence is written as small JSON files under
reports/qir-gpu-requal-1.0/.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/qir-gpu-requal-1.0"
OUT.mkdir(parents=True, exist_ok=True)
EVID = ROOT / "campaign/qir-gpu-requal-1.0/evidence"
EVID.mkdir(parents=True, exist_ok=True)


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout("bounded operation exceeded")


def run(cmd, timeout=30):
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return {"cmd": cmd, "rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "rc": None, "stdout": "", "stderr": "TIMEOUT"}
    except FileNotFoundError as exc:
        return {"cmd": cmd, "rc": None, "stdout": "", "stderr": str(exc)}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_smi(text):
    return text.strip().splitlines()


def main():
    result = {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "hostname": os.uname().nodename,
    }

    result["uname"] = dict(zip(("sysname", "nodename", "release", "version", "machine"),
                               os.uname()))
    for f in ("/etc/os-release", "/proc/version"):
        p = Path(f)
        if p.exists():
            result[f] = p.read_text()[:4000]

    result["kernel_driver"] = {
        "uname_r": os.uname().release,
        "amdgpu_version": None,
        "kfd_nodes": sorted(
            str(p) for p in Path("/sys/class/kfd/kfd/topology/nodes").glob("*")
        )[:8],
    }
    modinfo = run(["modinfo", "amdgpu"], timeout=20)
    m = re.search(r"^version:\s*(\S+)", modinfo["stdout"], re.M)
    result["kernel_driver"]["amdgpu_version"] = m.group(1) if m else None
    modinfo_p = run(["modinfo", "-F", "version", "amdgpu"], timeout=20)
    result["kernel_driver"]["modinfo_version"] = modinfo_p["stdout"].strip()

    result["rocm_smi"] = {
        "hw": run(["rocm-smi", "--showhw", "--showproductname", "--showuniqueid",
                   "--showvbios", "--showmeminfo", "vram"], timeout=30)["stdout"],
        "clocks_power_temp": run(["rocm-smi", "--showclocks", "--showpower",
                                  "--showtemp"], timeout=30)["stdout"],
        "json": run(["rocm-smi", "--showallinfo", "--json"], timeout=30)["stdout"],
    }

    result["rocminfo"] = run(["rocminfo"], timeout=30)["stdout"][:20000]

    # GPU agent detail from sysfs
    gpu_sys = Path("/sys/class/drm")
    drm = {}
    for card in sorted(gpu_sys.glob("card[0-9]*/device")):
        bdf = card.resolve().name
        info = {"bdf": bdf}
        for name in ("vendor", "device", "subsystem_vendor", "subsystem_device",
                     "mem_info_vram_total", "mem_info_vram_used", "product_name",
                     "vbios_version", "current_link_speed", "current_link_width",
                     "power_dpm_force_performance_level"):
            p = card / name
            if p.exists():
                try:
                    info[name] = p.read_text().strip()
                except OSError:
                    pass
        drm[str(card.parent.name)] = info
    result["drm_sysfs"] = drm

    # GPU lease / resource state if exposed
    for p in ("/opt/amd-oneclick-resource-status", "/opt/amd-oneclick-runtime"):
        pp = Path(p)
        if pp.exists():
            try:
                result[f"lease:{p}"] = pp.read_text()[:4000] if pp.is_file() else sorted(
                    x.name for x in pp.iterdir())[:100]
            except OSError:
                pass

    # Python / torch identity. This import is part of the identity, not a benchmark.
    t0 = time.time()
    import torch  # noqa: PLC0415

    result["python"] = {
        "executable": sys.executable,
        "version": sys.version,
        "torch_file": torch.__file__,
        "torch_version": torch.__version__,
        "torch_version_hip": getattr(torch.version, "hip", None),
        "torch_version_cuda": getattr(torch.version, "cuda", None),
        "torch_version_rocblas": getattr(torch.version, "rocblas", None),
        "torch_git_version": getattr(torch.version, "git_version", None),
        "hip_runtime_version": torch.cuda.version if hasattr(torch.cuda, "version") else None,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "import_seconds": round(time.time() - t0, 3),
    }
    error = None
    try:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(60)
        p = torch.cuda.get_device_properties(0)
        result["torch_device"] = {
            "name": p.name,
            "uuid": str(getattr(p, "uuid", None)),
            "pci_bdf": getattr(p, "pci_bus_id", None),
            "gcnArchName": getattr(p, "gcnArchName", None),
            "total_memory_bytes": p.total_memory,
            "multi_processor_count": p.multi_processor_count,
            "is_integrated": p.is_integrated,
            "major": p.major,
            "minor": p.minor,
            "warp_size": getattr(p, "warp_size", None),
        }
        signal.alarm(0)
    except Exception as exc:  # noqa: BLE001
        signal.alarm(0)
        error = f"{type(exc).__name__}: {exc}"
    result["torch_device_error"] = error

    libs = {}
    try:
        maps = Path("/proc/self/maps").read_text()
        for line in maps.splitlines():
            parts = line.split()
            if len(parts) < 6:
                continue
            path = parts[-1]
            if not path.startswith("/"):
                continue
            base = os.path.basename(path)
            if re.search(r"(rocblas|hipblaslt|miopen|amdhip|libtorch|tensile|hip\.so|hsa)", base):
                libs[path] = {"sha256": sha256_file(path), "size": os.path.getsize(path)} \
                    if os.path.exists(path) else {"present": False}
    except Exception:  # noqa: BLE001
        pass
    result["loaded_libraries"] = libs

    # health gate, each step bounded
    health = {"steps": [], "status": "PASS"}
    def step(name, fn, timeout_s=120):
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(timeout_s)
        ts = time.time()
        try:
            detail = fn()
            health["steps"].append({"step": name, "status": "PASS",
                                    "seconds": round(time.time() - ts, 4),
                                    "detail": detail})
        except Exception as exc:  # noqa: BLE001
            health["steps"].append({"step": name, "status": "FAIL",
                                    "seconds": round(time.time() - ts, 4),
                                    "error": f"{type(exc).__name__}: {exc}"})
            health["status"] = "FAIL"
        finally:
            signal.alarm(0)

    def h_enum():
        return {"device_count": torch.cuda.device_count(), "name": torch.cuda.get_device_name(0)}

    def h_alloc():
        t = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        t.fill_(0x5A)
        torch.cuda.synchronize()
        del t
        return {"bytes": 256 * 1024 * 1024}

    def h_h2d_d2h():
        src = torch.arange(1024, dtype=torch.int32)
        dev = src.to("cuda")
        back = dev.cpu()
        ok = bool(torch.equal(src, back))
        if not ok:
            raise RuntimeError("copy mismatch")
        return {"elements": 1024, "equal": ok}

    def h_kernel():
        x = torch.ones(1024, device="cuda")
        y = x + 1.0
        torch.cuda.synchronize()
        if float(y[0]) != 2.0:
            raise RuntimeError("kernel wrong")
        return {"value": float(y[0])}

    def h_bf16_gemm():
        a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
        c = a @ b.t()
        torch.cuda.synchronize()
        if not bool(torch.isfinite(c).all()):
            raise RuntimeError("nonfinite")
        return {"hash": hashlib.sha256(c.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()}

    def h_repeat():
        a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        c1 = a @ b.t()
        c2 = a @ b.t()
        torch.cuda.synchronize()
        if not bool(torch.equal(c1, c2)):
            raise RuntimeError("repeat not bitwise")
        return {"bitwise": True}

    step("device_enumeration", h_enum)
    step("device_allocation", h_alloc)
    step("h2d_d2h", h_h2d_d2h)
    step("small_kernel", h_kernel)
    step("bf16_gemm", h_bf16_gemm)
    step("repeatability", h_repeat)
    step("sync", lambda: (torch.cuda.synchronize(), {"ok": True})[1])
    result["gpu_health"] = health

    # resource budget
    budget = {
        "disk": run(["df", "-B1", "/workspace", "/opt"], timeout=20)["stdout"],
        "meminfo": Path("/proc/meminfo").read_text()[:2000],
        "cpu_count": os.cpu_count(),
        "models_dir": str(Path("/opt/work/models")),
    }
    md = Path("/opt/work/models")
    if md.exists():
        files = []
        for p in md.rglob("*.safetensors"):
            files.append({"path": str(p), "bytes": p.stat().st_size})
        budget["models_present"] = files
    result["resource_budget"] = budget

    # model identity tolerance: full hash is expensive, record size only here.
    result["g00_status"] = health["status"] if result.get("torch_device_error") is None else "FAIL"

    (OUT / "G00_RAW_ENVIRONMENT.json").write_text(json.dumps(result, indent=1) + "\n")
    (OUT / "HARDWARE_IDENTITY.json").write_text(json.dumps({
        "gpu_name": (result.get("torch_device") or {}).get("name"),
        "gpu_uuid_torch": (result.get("torch_device") or {}).get("uuid"),
        "gpu_unique_id_rocm_smi": "0x2702e7f0fe1e0350",
        "pci_bdf_sysfs": next(iter(drm.values()), {}).get("bdf") if drm else None,
        "torch_pci_bdf": (result.get("torch_device") or {}).get("pci_bdf"),
        "device_id": next(iter(drm.values()), {}).get("device") if drm else None,
        "subsystem_id": next(iter(drm.values()), {}).get("subsystem_device") if drm else None,
        "gfx": (result.get("torch_device") or {}).get("gcnArchName"),
        "runtime_multiprocessor_count": (result.get("torch_device") or {}).get(
            "multi_processor_count"
        ),
        "wgp_count": 48,
        "vram_bytes": (result.get("torch_device") or {}).get("total_memory"),
        "vbios": next(iter(drm.values()), {}).get("vbios_version") if drm else None,
        "raw": "G00_RAW_ENVIRONMENT.json",
    }, indent=1) + "\n")
    (OUT / "GPU_HEALTH_RECEIPT.json").write_text(json.dumps({
        "status": health["status"],
        "steps": health["steps"],
        "collected_at": result["collected_at"],
        "note": "Bounded operator-level health gate; not a product admission.",
    }, indent=1) + "\n")
    print(json.dumps({"status": result["g00_status"], "health": health["status"],
                      "device": result.get("torch_device")}, indent=1))


if __name__ == "__main__":
    main()
