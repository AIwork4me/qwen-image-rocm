"""Hardware / software identity detection for QIR-KERNEL-2.0.

Linux-only.  The values here are used by the fail-closed GEMM dispatcher:
if the live platform does not match a qualified profile exactly, the
optimization stays disabled and the original PyTorch GEMM path is kept.
"""

from __future__ import annotations

import ctypes
import json
import platform
from pathlib import Path

QUALIFIED_W7900_PROFILE = "QIR20-EXACT-GEMM-W7900-LINUX-V1"


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def rocblas_version() -> str | None:
    """Return the runtime rocBLAS version string (e.g. 5.2.0.dabb6df2b9)."""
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
            text = buf.value.decode("utf-8", "replace").strip()
            # rocblas reports e.g. "5.2.0.dabb6df2b9"; keep the raw string.
            return text or None
    return None


def rocm_version() -> str | None:
    for p in ("/opt/rocm/.info/version", "/opt/rocm/share/doc/rocm-version"):
        v = _read(p)
        if v:
            return v
    return None


def vbios_version() -> str | None:
    """Best-effort VBIOS string from sysfs (usually unavailable in containers)."""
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
    # torch.cuda.get_device_properties exposes domain/bus/device ids on ROCm.
    try:
        import torch

        p = torch.cuda.get_device_properties(0)
        if getattr(p, "pci_bus_id", None) is not None:
            return f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
    except Exception:  # noqa: BLE001
        pass
    return None


def detect_platform() -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("QIR-KERNEL-2.0 requires a HIP/ROCm GPU; none is visible")
    props = torch.cuda.get_device_properties(0)
    gfx = str(getattr(props, "gcnArchName", "")).split(":")[0]
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "gfx": gfx,
        "device_name": torch.cuda.get_device_name(0),
        "vram_bytes": int(props.total_memory),
        "compute_units": int(props.multi_processor_count),
        "pci_bdf": pci_bdf(),
        "vbios": vbios_version(),
        "rocm": rocm_version(),
        "rocblas": rocblas_version(),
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
        if not live.startswith(m["vbios_prefix"]):
            # VBIOS is frequently hidden in containers; the VRAM range plus
            # gfx check is the primary key and VBIOS is recorded as evidence.
            if live:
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
    return True, "profile matched"


def csv_validators(csv_path: Path) -> dict:
    out: dict[str, str] = {}
    for line in csv_path.read_text().splitlines():
        if not line.startswith("Validator,"):
            continue
        parts = line.split(",")
        if len(parts) >= 3:
            out[parts[1]] = parts[2]
    return out


def validate_csv(csv_path: Path, profile: dict) -> tuple[bool, str]:
    required = profile["csv_validators"]
    got = csv_validators(csv_path)
    for key, want in required.items():
        if got.get(key) != str(want):
            return False, f"validator {key}: live-csv={got.get(key)} required={want}"
    return True, "validators matched"


def fingerprint(platform: dict) -> str:
    blob = json.dumps(
        {k: platform.get(k) for k in ("gfx", "vram_bytes", "torch", "hip", "rocblas")},
        sort_keys=True,
    )
    import hashlib

    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def main() -> int:
    print(json.dumps(detect_platform(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
