"""Hardware / software identity detection for QIR-KERNEL-2.1.

Linux-only.  Every value used by the fail-closed dispatchers comes from the
live process; a profile only authorizes a path when every compared field
matches.  The W7900 and RX 7900 XTX are both gfx1100 but are different SKUs:
their VRAM, solution IDs, workspaces and best algorithms are not shared.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import platform
from pathlib import Path

QUALIFIED_W7900_PROFILE = "QIR21-EXACT-GEMM-W7900-LINUX-V1"


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def rocblas_version() -> str | None:
    """Return the runtime rocBLAS version string (best effort, informational)."""
    for name in ("librocblas.so.5", "librocblas.so"):
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        try:
            fn = lib.rocblas_get_version_string
        except AttributeError:
            continue
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        buf = ctypes.create_string_buffer(256)
        try:
            rc = fn(buf, len(buf))
        except Exception:  # noqa: BLE001 - version probe must never break import
            return None
        if rc == 0:
            return buf.value.decode("utf-8", "replace").strip() or None
    return None


def rocm_version() -> str | None:
    for p in ("/opt/rocm/.info/version", "/opt/rocm/share/doc/rocm-version"):
        v = _read(p)
        if v:
            return v
    return None


def vbios_version() -> str | None:
    base = Path("/sys/class/drm")
    try:
        cards = sorted(base.glob("card[0-9]*/device/vbios_version"))
    except OSError:
        return None
    for card in cards:
        v = _read(str(card))
        if v:
            return v
    return None


def pci_bdf() -> str | None:
    try:
        import torch

        p = torch.cuda.get_device_properties(0)
        if getattr(p, "pci_bus_id", None) is not None:
            return f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
    except Exception:  # noqa: BLE001
        pass
    return None


def device_uuid() -> str | None:
    try:
        import torch

        return str(torch.cuda.get_device_properties(0).uuid)
    except Exception:  # noqa: BLE001
        return None


def live_tunable_validators() -> dict[str, str]:
    """Live validator strings exactly as PyTorch TunableOp compares them."""
    try:
        import torch.cuda.tunable as tunable

        return {k: str(v) for k, v in tunable.get_validators()}
    except Exception:  # noqa: BLE001
        return {}


def detect_platform() -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("QIR-KERNEL-2.1 requires a HIP/ROCm GPU; none is visible")
    props = torch.cuda.get_device_properties(0)
    gfx = str(getattr(props, "gcnArchName", "")).split(":")[0]
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "linux": platform.system() == "Linux",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "gfx": gfx,
        "device_name": torch.cuda.get_device_name(0),
        "device_uuid": device_uuid(),
        "vram_bytes": int(props.total_memory),
        "compute_units": int(props.multi_processor_count),
        "pci_bdf": pci_bdf(),
        "vbios": vbios_version(),
        "rocm": rocm_version(),
        "rocblas": rocblas_version(),
        "tunable_validators": live_tunable_validators(),
    }
    return info


def profile_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "configs"


def load_profile(name: str) -> dict:
    return json.loads((profile_dir() / name).read_text())


def _vram_matches(value: int, spec: dict) -> bool:
    lo, hi = spec.get("vram_bytes_range", [0, 1 << 62])
    return int(lo) <= value <= int(hi)


def match_profile(platform: dict, profile: dict) -> tuple[bool, str]:
    m = profile.get("match", {})
    if m.get("gfx") and platform.get("gfx") != m["gfx"]:
        return False, f"gfx mismatch: live={platform.get('gfx')} required={m['gfx']}"
    if "vram_bytes_range" in m and not _vram_matches(platform.get("vram_bytes", 0), m):
        return False, "vram outside qualified range"
    if m.get("vbios_prefix"):
        live = platform.get("vbios") or ""
        if live and not live.startswith(m["vbios_prefix"]):
            return False, f"vbios mismatch: live={live} required_prefix={m['vbios_prefix']}"
    if platform.get("torch") != profile["stack"]["torch"]:
        return (
            False,
            f"torch mismatch: live={platform.get('torch')} required={profile['stack']['torch']}",
        )
    if platform.get("hip") != profile["stack"]["hip"]:
        return False, f"hip mismatch: live={platform.get('hip')} required={profile['stack']['hip']}"
    if profile["stack"].get("rocblas") and platform.get("rocblas") != profile["stack"]["rocblas"]:
        return False, (
            f"rocblas mismatch: live={platform.get('rocblas')} "
            f"required={profile['stack']['rocblas']}"
        )
    live_val = platform.get("tunable_validators") or {}
    for key, want in profile.get("csv_validators", {}).items():
        got = live_val.get(key)
        if got is not None and got != str(want):
            return False, f"live validator {key}: live={got} required={want}"
    return True, "profile matched"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(platform: dict) -> str:
    blob = json.dumps(
        {
            k: platform.get(k)
            for k in ("gfx", "vram_bytes", "torch", "hip", "rocblas", "tunable_validators")
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def main() -> int:
    print(json.dumps(detect_platform(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
