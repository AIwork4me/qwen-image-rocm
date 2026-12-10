"""R03.1 WSL2 prerequisite probe — records the real blocker with evidence."""

import json
import subprocess
import sys
import time


def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout, shell=isinstance(cmd, str))

        def dec(b):
            for enc in ("utf-16-le", "utf-8", "mbcs"):
                try:
                    return b.decode(enc)
                except Exception:
                    continue
            return b.decode("utf-8", "replace")

        return {
            "cmd": cmd,
            "returncode": p.returncode,
            "stdout": dec(p.stdout)[-4000:],
            "stderr": dec(p.stderr)[-4000:],
        }
    except Exception as exc:
        return {"cmd": cmd, "error": str(exc)}


def reg(key):
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            n = winreg.QueryInfoKey(k)[0]
            return {"exists": True, "subkeys": n}
    except FileNotFoundError:
        return {"exists": False}
    except Exception as exc:
        return {"exists": None, "error": str(exc)}


def main():
    out = {
        "schema": "qir-xtx-wsl2-prerequisite-probe/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checks": {},
    }
    out["checks"]["wsl_status"] = run(["wsl.exe", "--status"])
    out["checks"]["wsl_version"] = run(["wsl.exe", "--version"])
    out["checks"]["wsl_list"] = run(["wsl.exe", "--list", "--verbose"])
    out["checks"]["optional_features"] = {}
    for feature in ("Microsoft-Windows-Subsystem-Linux", "VirtualMachinePlatform"):
        out["checks"]["optional_features"][feature] = run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-WindowsOptionalFeature -Online -FeatureName %s).State" % feature,
            ]
        )
    out["checks"]["lxss_registry"] = reg(r"SOFTWARE\Microsoft\Windows\CurrentVersion\Lxss")
    out["checks"]["dev_dxg"] = {
        "path": "/dev/dxg",
        "visible_from_windows": False,
        "note": "guest-only device node; cannot exist before a WSL2 distro is installed",
    }
    # elevation state of this process
    try:
        import ctypes

        out["is_admin"] = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        out["is_admin"] = None
    out["blocker"] = None
    st = out["checks"]["wsl_status"]
    if st.get("returncode", 0) != 0 or "not installed" in (st.get("stderr", "") + st.get("stdout", "")).lower():
        out["blocker"] = {
            "status": "WSL2_NOT_INSTALLED",
            "required_actions": [
                "enable optional feature Microsoft-Windows-Subsystem-Linux",
                "enable optional feature VirtualMachinePlatform",
                "install/update the WSL2 kernel package",
                "install a ROCm-10.2-supported distro (Ubuntu 24.04 LTS is the candidate, to be confirmed against official docs)",
            ],
            "requires_elevation": True,
            "requires_reboot": True,
            "authorization": "project owner deferred WSL installation until the Windows Native ROCm 10.2 track was qualified (recorded 2026-12-10)",
        }
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(
        json.dumps(
            {
                "is_admin": out["is_admin"],
                "blocker": out["blocker"],
                "wsl_status_rc": out["checks"]["wsl_status"].get("returncode"),
                "lxss": out["checks"]["lxss_registry"],
            },
            indent=1,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
