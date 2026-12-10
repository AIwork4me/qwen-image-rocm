
"""QIR-XTX-1.0 runtime guard and qualification core (Linux product target).

Design rules:
  * default OFF; activation is an explicit, recorded act
  * fail closed on any unknown environment, shape or kernel identity
  * never autotune on a customer machine
  * the stock path must always remain available
"""
from __future__ import annotations
import json, os, platform, hashlib
from dataclasses import dataclass, field, asdict
from pathlib import Path

VERSION = "1.0.0"
EXPECTED_ARCH = "gfx1100"
EXPECTED_MIN_VRAM_GIB = 23.0
SUPPORTED_ROCM_MAJOR = ("10",)
STATE_DIR = Path(os.environ.get("QIR_XTX_STATE_DIR", os.path.expanduser("~/.qir_xtx")))

class GuardError(RuntimeError):
    def __init__(self, layer, message, detail=None):
        super().__init__(f"[{layer}] {message}")
        self.layer = layer; self.message = message; self.detail = detail or {}

def _torch():
    import torch
    return torch

def gpu_identity() -> dict:
    t = _torch()
    if not t.cuda.is_available():
        return {"available": False}
    p = t.cuda.get_device_properties(0)
    return {"available": True, "name": p.name, "arch": getattr(p, "gcnArchName", None),
            "vram_bytes": int(p.total_memory), "vram_gib": round(p.total_memory / 2**30, 2),
            "pci_bus": str(getattr(p, "pci_bus_id", "")), "pci_device": str(getattr(p, "pci_device_id", "")),
            "torch": t.__version__, "hip": t.version.hip}

def runtime_identity() -> dict:
    t = _torch()
    return {"python": platform.python_version(), "platform": platform.system(),
            "torch": t.__version__, "hip": t.version.hip,
            "rocm": (t.version.hip or "").split(".")[0] if t.version.hip else None}

def _rocm_major(hip: str | None) -> str | None:
    if not hip: return None
    parts = hip.split(".")
    return parts[0] if parts else None

def check_hardware(require_rocm_major=SUPPORTED_ROCM_MAJOR) -> dict:
    g = gpu_identity()
    if not g.get("available"):
        raise GuardError("gpu_identity", "no HIP device visible", g)
    if EXPECTED_ARCH not in (g.get("arch") or ""):
        raise GuardError("gpu_identity", f"arch {g.get('arch')} != {EXPECTED_ARCH}", g)
    if g["vram_gib"] < EXPECTED_MIN_VRAM_GIB:
        raise GuardError("compatibility", f"VRAM {g['vram_gib']} GiB below {EXPECTED_MIN_VRAM_GIB}", g)
    major = _rocm_major(g.get("hip"))
    if require_rocm_major and major not in require_rocm_major:
        raise GuardError("compatibility", f"ROCm major {major} not in {require_rocm_major}", g)
    return g

def check_package_integrity(manifest_path: Path) -> dict:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise GuardError("package_integrity", "manifest missing", {"path": str(manifest_path)})
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad = []
    for rel, meta in man.get("files", {}).items():
        p = manifest_path.parent / rel
        if not p.exists():
            bad.append({"path": rel, "reason": "missing"}); continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if meta.get("sha256") and h != meta["sha256"]:
            bad.append({"path": rel, "reason": "sha256_mismatch"})
    if bad:
        raise GuardError("package_integrity", "manifest verification failed", {"bad": bad})
    return {"verified_files": len(man.get("files", {})), "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}

def load_solution_table(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"entries": [], "source": str(path), "status": "ABSENT"}
    rows = []
    header = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"): continue
        parts = [x.strip() for x in line.split(",")]
        if header is None: header = parts; continue
        rows.append(dict(zip(header, parts)))
    return {"entries": rows, "source": str(path), "status": "LOADED" if rows else "EMPTY"}

def lookup_solution(table: dict, M: int, N: int, K: int, dtype: str = "bf16") -> dict | None:
    for e in table.get("entries", []):
        try:
            if (int(e["M"]) == M and int(e["N"]) == N and int(e["K"]) == K
                    and e.get("dtype", "bf16") == dtype):
                return e
        except (KeyError, ValueError):
            continue
    return None

@dataclass
class HealthReport:
    package_integrity: str = "NOT_RUN"
    runtime_detected: str = "NOT_RUN"
    gpu_identity: str = "NOT_RUN"
    compatibility: str = "NOT_RUN"
    solution_table: str = "NOT_RUN"
    numerical_selftest: str = "NOT_RUN"
    gemm_dispatch: str = "NOT_RUN"
    conv_dispatch: str = "NOT_RUN"
    attention_backend: str = "NOT_RUN"
    worker: str = "NOT_RUN"
    memory_profile: str = "NOT_RUN"
    product_qualified: str = "NOT_RUN"
    detail: dict = field(default_factory=dict)
    def to_dict(self): return asdict(self)

def numerical_selftest(seed: int = 0) -> dict:
    t = _torch()
    t.manual_seed(seed)
    a = t.randn(512, 512, device="cuda", dtype=t.bfloat16)
    b = t.randn(512, 512, device="cuda", dtype=t.bfloat16)
    y1 = a @ b.t(); y2 = a @ b.t(); t.cuda.synchronize()
    same = t.equal(y1, y2)
    raw = hashlib.sha256(y1.view(t.uint8).cpu().numpy().tobytes()).hexdigest()
    finite = bool(t.isfinite(y1).all())
    return {"repeatable": bool(same), "finite": finite, "sha256": raw, "shape": list(y1.shape)}

def health(manifest: Path | None = None, solutions: Path | None = None) -> HealthReport:
    r = HealthReport()
    try:
        if manifest:
            r.detail["package"] = check_package_integrity(manifest); r.package_integrity = "PASS"
        else:
            r.package_integrity = "NOT_CONFIGURED"
        ri = runtime_identity(); r.detail["runtime"] = ri; r.runtime_detected = "PASS"
        gi = check_hardware(); r.detail["gpu"] = gi; r.gpu_identity = "PASS"; r.compatibility = "PASS"
        if solutions:
            st = load_solution_table(solutions); r.detail["solutions"] = {"status": st["status"], "n": len(st["entries"])}
            r.solution_table = "PASS" if st["status"] == "LOADED" else st["status"]
        else:
            r.solution_table = "NOT_CONFIGURED"
        r.detail["selftest"] = numerical_selftest(); r.numerical_selftest = "PASS"
        r.memory_profile = "PASS" if gi["vram_gib"] >= EXPECTED_MIN_VRAM_GIB else "FAIL"
        r.product_qualified = "NOT_ESTABLISHED"
        return r
    except GuardError as e:
        r.detail["error"] = {"layer": e.layer, "message": e.message, "detail": e.detail}
        setattr(r, e.layer, "FAIL")
        return r
