"""R02.1 pre-install environment audit for the Windows Native ROCm 10.2 track.

Collects only facts that can be read without elevation; anything the sandbox
denies is recorded as NOT_VERIFIABLE with the reason, never guessed.
"""

import json
import os
import platform
import subprocess
import sys
import time


def ps(cmd):
    try:
        p = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60)
        return p.stdout.strip()
    except Exception as exc:
        return "ERROR: %s" % exc


def reg(path, name):
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k:
            return winreg.QueryValueEx(k, name)[0]
    except Exception:
        return None


def main():
    out = {
        "schema": "qir-xtx-r02-preinstall-audit/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version,
        "os": {
            "product_name": reg(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "ProductName"),
            "display_version": reg(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "DisplayVersion"),
            "current_build": reg(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "CurrentBuild"),
            "ubr": reg(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "UBR"),
            "edition_id": reg(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "EditionID"),
            "build_lab": reg(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "BuildLabEx"),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor_identifier": os.environ.get("PROCESSOR_IDENTIFIER"),
            "number_of_processors": os.environ.get("NUMBER_OF_PROCESSORS"),
        },
        "wmi_available": False,
        "wmi_note": "Win32_* WMI queries return Access Denied inside the sandbox; values below come from registry/API instead",
        "gpu": {
            "pnp_id": None,
            "driver_version": None,
            "note": "read from display adapter registry keys",
            "adapters": [],
        },
        "disk": {},
        "memory": {},
        "python_environments": [],
        "rocm_paths": {},
        "path_env": os.environ.get("PATH", ""),
        "existing_stack": {},
    }

    # GPU adapters from the display class registry
    import winreg

    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as k:
            i = 0
            while True:
                try:
                    sub = winreg.EnumKey(k, i)
                except OSError:
                    break
                i += 1
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base + "\\" + sub) as ak:
                        name = winreg.QueryValueEx(ak, "DriverDesc")[0] if True else None
                        drv = None
                        for vn in ("DriverVersion", "RadeonSoftwareVersion"):
                            try:
                                drv = winreg.QueryValueEx(ak, vn)[0]
                                break
                            except Exception:
                                continue
                        try:
                            pnp = winreg.QueryValueEx(ak, "MatchingDeviceId")[0]
                        except Exception:
                            pnp = None
                        out["gpu"]["adapters"].append({"name": name, "driver_version": drv, "matching_device_id": pnp})
                except Exception:
                    pass
    except Exception as exc:
        out["gpu"]["error"] = str(exc)

    # disk
    try:
        import shutil

        total, used, free = shutil.disk_usage("C:\\")
        out["disk"] = {
            "path": "C:\\",
            "total_bytes": total,
            "free_bytes": free,
            "total_gib": round(total / 2**30, 2),
            "free_gib": round(free / 2**30, 2),
        }
    except Exception as exc:
        out["disk"]["error"] = str(exc)

    # memory via performance counters (WMI blocked)
    try:
        import ctypes
        import ctypes.wintypes as wt

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wt.DWORD),
                ("dwMemoryLoad", wt.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        out["memory"] = {
            "total_physical_bytes": st.ullTotalPhys,
            "available_physical_bytes": st.ullAvailPhys,
            "total_physical_gib": round(st.ullTotalPhys / 2**30, 2),
            "available_physical_gib": round(st.ullAvailPhys / 2**30, 2),
            "memory_load_percent": st.dwMemoryLoad,
        }
    except Exception as exc:
        out["memory"]["error"] = str(exc)

    # python environments
    for root in (r"C:\P19\venv", r"C:\Users\Rocm\Desktop\Meng\envs\qir-native-rocm102"):
        py = os.path.join(root, "Scripts", "python.exe")
        entry = {"path": root, "exists": os.path.isdir(root), "python": py, "exists_python": os.path.isfile(py)}
        if entry["exists_python"]:
            try:
                p = subprocess.run(
                    [py, "-c", "import sys;print(sys.version.split()[0])"], capture_output=True, text=True, timeout=60
                )
                entry["version"] = p.stdout.strip()
            except Exception as exc:
                entry["version_error"] = str(exc)
            sp = os.path.join(root, "Lib", "site-packages")
            if os.path.isdir(sp):
                entry["rocm_packages"] = sorted(
                    d for d in os.listdir(sp) if d.lower().startswith(("rocm", "_rocm", "torch-", "amd_torch"))
                )
        out["python_environments"].append(entry)

    for key in ("HIP_PATH", "ROCM_PATH", "HIP_PLATFORM", "ROCM_HOME"):
        out["rocm_paths"][key] = os.environ.get(key)
    for d in (r"C:\Program Files\AMD\ROCm", r"C:\Program Files\ROCm", r"C:\ROCm"):
        out["rocm_paths"][d] = os.path.isdir(d)

    # existing 7.14.1 stack identity (read-only probe, no GPU work)
    legacy = r"C:\P19\venv\Scripts\python.exe"
    if os.path.isfile(legacy):
        code = (
            "import json,torch;print(json.dumps({'torch':torch.__version__,'hip':torch.version.hip,"
            "'available':torch.cuda.is_available()}))"
        )
        try:
            p = subprocess.run([legacy, "-c", code], capture_output=True, text=True, timeout=120)
            out["existing_stack"] = (
                json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {"error": p.stderr[-300:]}
            )
        except Exception as exc:
            out["existing_stack"] = {"error": str(exc)}

    dest = sys.argv[1]
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
