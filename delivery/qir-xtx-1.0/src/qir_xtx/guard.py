"""QIR-XTX runtime guard and layered health check (Linux transfer scaffold).

Design rules
------------
* default OFF; activation is an explicit, recorded act
* fail closed on unknown environment, unknown signature or unknown kernel identity
* never autotune on a customer machine
* the stock path always remains available
* a numerical PASS is never reported as a dispatch PASS
* physical VRAM capacity is never reported as a memory profile PASS
* this build contains no runtime implementation: no state may claim ACTIVE

The module is the public facade for the package.  Each guard layer lives in its
own module (``identity``, ``manifest``, ``solutions``, ``numerics``, ``dispatch``,
``memory``, ``state``) so the evidence behind every status is inspectable.
"""

from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import PRODUCT_ADMISSION
from . import dispatch as dispatch_module
from . import identity as identity_module
from . import manifest as manifest_module
from . import memory as memory_module
from . import numerics as numerics_module
from .errors import GuardError
from .identity import evaluate_identity, probe_sdk_identity
from .solutions import (
    GemmSignature,
    load_solution_table,
    lookup_solution,
    table_summary,
)
from .state import RUNTIME_IMPLEMENTATION_AVAILABLE

VERSION = "1.1.0"
EXPECTED_ARCH = "gfx1100"
TARGET_SDK = identity_module.TARGET_SDK_TEXT

#: Hardware capacity floor for the reference card.  This is a hardware gate, it
#: is *not* a memory profile and must never set ``memory_profile = PASS``.
EXPECTED_MIN_VRAM_GIB = 23.0

STATE_DIR = Path(os.environ.get("QIR_XTX_STATE_DIR", os.path.expanduser("~/.qir_xtx")))

__all__ = [
    "GuardError", "VERSION", "EXPECTED_ARCH", "TARGET_SDK", "EXPECTED_MIN_VRAM_GIB",
    "STATE_DIR", "HealthReport", "gpu_identity", "runtime_identity", "check_hardware",
    "check_package_integrity", "load_solution_table", "lookup_solution",
    "table_summary", "GemmSignature", "numerical_selftest", "health",
]


def _torch():
    import torch
    return torch


def gpu_identity() -> dict:
    """Read the HIP device facts.  Returns ``available=False`` instead of raising."""
    try:
        torch = _torch()
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"available": False, "reason": f"torch import failed: {exc}"}
    try:
        if not torch.cuda.is_available():
            return {"available": False, "reason": "torch reports no HIP device"}
        props = torch.cuda.get_device_properties(0)
        return {
            "available": True,
            "name": props.name,
            "arch": getattr(props, "gcnArchName", None),
            "vram_bytes": int(props.total_memory),
            "vram_gib": round(int(props.total_memory) / 2 ** 30, 2),
            "pci_bus": str(getattr(props, "pci_bus_id", "")),
            "pci_device": str(getattr(props, "pci_device_id", "")),
            "torch": torch.__version__,
            "hip": getattr(torch.version, "hip", None),
        }
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"available": False, "reason": f"GPU probe failed: {exc}"}


def runtime_identity() -> dict:
    """Runtime facts.  Never raises: a missing torch is an observed fact."""
    facts: dict = {"python": platform.python_version(), "platform": platform.system(),
                   "platform_release": platform.release()}
    try:
        torch = _torch()
        facts["torch"] = torch.__version__
        facts["hip"] = getattr(torch.version, "hip", None)
        facts["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        facts["torch"] = None
        facts["hip"] = None
        facts["cuda_available"] = False
        facts["torch_error"] = str(exc)
    discovered = identity_module.discover_sdk_version()
    facts["rocm_sdk"] = discovered["rocm_sdk_version"]
    facts["sdk_version_source"] = discovered["sdk_version_source"]
    facts["rocm_root"] = discovered["root"]
    return facts


def check_hardware(required_sdk: str = TARGET_SDK, identity=None, gpu: dict | None = None,
                   min_vram_gib: float | None = EXPECTED_MIN_VRAM_GIB) -> dict:
    """Hardware + SDK identity gate.

    Raises ``GuardError`` with code ``SDK_IDENTITY_NOT_ESTABLISHED`` when the SDK
    identity cannot be established, and ``SDK_VERSION_NOT_TARGET`` when the
    identity is established but is not the delivery target.
    """
    g = dict(gpu) if gpu is not None else gpu_identity()
    if not g.get("available"):
        raise GuardError("gpu_identity", "GPU_UNAVAILABLE", "no HIP device visible", g)
    arch = str(g.get("arch") or "")
    if EXPECTED_ARCH not in arch:
        raise GuardError("gpu_identity", "ARCH_MISMATCH",
                         f"arch {g.get('arch')!r} does not contain {EXPECTED_ARCH}", g)
    if min_vram_gib is not None and float(g.get("vram_gib") or 0) < float(min_vram_gib):
        raise GuardError("compatibility", "VRAM_BELOW_FLOOR",
                         f"VRAM {g.get('vram_gib')} GiB is below the hardware floor "
                         f"{min_vram_gib} GiB (capacity gate only, not a memory profile)", g)

    parsed = identity_module.parse_version(required_sdk)
    if parsed is None:
        raise GuardError("sdk_identity", "TARGET_INVALID",
                         f"required SDK {required_sdk!r} is not MAJOR.MINOR",
                         {"required_sdk": required_sdk})

    identity = identity if identity is not None else probe_sdk_identity(gpu=g)
    evaluation = evaluate_identity(identity, target_major=parsed[0], target_minor=parsed[1])
    if evaluation["status"] != "SDK_IDENTITY_ESTABLISHED":
        codes = [r["code"] for r in evaluation["rejections"] if r.get("identity_level")]
        raise GuardError(
            "sdk_identity", "SDK_IDENTITY_NOT_ESTABLISHED",
            "ROCm SDK identity cannot be established from the observed evidence",
            {"rejections": codes, "identity_sha256": evaluation["identity_sha256"],
             "hip_runtime_version": identity.hip_runtime_version,
             "rocm_sdk_version": identity.rocm_sdk_version},
        )
    if not evaluation["accepted"]:
        raise GuardError(
            "sdk_identity", "SDK_VERSION_NOT_TARGET",
            "ROCm SDK identity is established but is not the delivery target",
            {"target": evaluation["target"],
             "observed": identity.rocm_sdk_version,
             "rejections": [r["code"] for r in evaluation["rejections"]]},
        )
    return {
        "gpu": g,
        "sdk_identity": evaluation,
        "hardware_capacity": memory_module.hardware_capacity(
            g.get("vram_bytes"), g.get("arch"), source="torch.cuda.get_device_properties"),
        "required_sdk": f"{parsed[0]}.{parsed[1]}",
    }


def check_package_integrity(manifest_path: Path, **kwargs) -> dict:
    """Verify the artifact manifest, failing closed on every violation."""
    return manifest_module.verify_manifest(Path(manifest_path), **kwargs)


@dataclass
class HealthReport:
    package_integrity: str = "NOT_RUN"
    runtime_detected: str = "NOT_RUN"
    gpu_identity: str = "NOT_RUN"
    sdk_identity: str = "NOT_RUN"
    compatibility: str = "NOT_RUN"
    solution_table: str = "NOT_RUN"
    numerical_selftest: str = "NOT_RUN"
    gemm_dispatch: str = "NOT_RUN"
    conv_dispatch: str = "NOT_IMPLEMENTED"
    attention_backend: str = "NOT_IMPLEMENTED"
    worker: str = "NOT_IMPLEMENTED"
    memory_profile: str = "NOT_RUN"
    product_qualified: str = "NOT_RUN"
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def numerical_selftest(seed: int = 0, shape=(512, 512)) -> dict:
    """Run the real bf16 matmul self-test on the HIP device."""
    runner = numerics_module.torch_cuda_runner(shape=shape, seed=seed)
    return numerics_module.selftest(runner, shape, "bf16")


def health(manifest: Path | None = None, solutions: Path | None = None,
           receipt: dict | None = None, *, gpu_probe=None, sdk_identity=None,
           selftest_runner=None) -> HealthReport:
    """Build the layered health report.  Every layer reports its own evidence."""
    report = HealthReport()
    report.detail["product_admission"] = PRODUCT_ADMISSION
    report.detail["package_label"] = "RESEARCH_ENGINEERING_CANDIDATE"
    report.detail["runtime_implementation_available"] = RUNTIME_IMPLEMENTATION_AVAILABLE
    report.detail["numerical_pass_implies_dispatch_pass"] = False
    report.detail["profile_default_state"] = "OFF"
    gpu: dict = {"available": False}

    # 1. package integrity ---------------------------------------------------
    if manifest:
        try:
            summary = check_package_integrity(Path(manifest))
            report.package_integrity = "PASS"
            report.detail["package"] = summary
        except GuardError as exc:
            report.package_integrity = "FAIL"
            report.detail["package_error"] = exc.to_dict()
    else:
        report.package_integrity = "NOT_CONFIGURED"

    # 2. runtime -------------------------------------------------------------
    try:
        report.detail["runtime"] = runtime_identity()
        report.runtime_detected = "PASS"
    except Exception as exc:  # pragma: no cover - defensive
        report.runtime_detected = "FAIL"
        report.detail["runtime_error"] = str(exc)

    # 3. GPU identity --------------------------------------------------------
    try:
        gpu = dict(gpu_probe()) if gpu_probe is not None else gpu_identity()
    except Exception as exc:
        gpu = {"available": False, "reason": f"gpu probe raised: {exc}"}
    report.detail["gpu"] = gpu
    if gpu.get("available"):
        arch = str(gpu.get("arch") or "")
        if EXPECTED_ARCH in arch:
            report.gpu_identity = "PASS"
        else:
            report.gpu_identity = "FAIL"
            report.detail["gpu_error"] = {"code": "ARCH_MISMATCH", "arch": arch}
    else:
        report.gpu_identity = "FAIL"
        report.detail["gpu_error"] = {"code": "GPU_UNAVAILABLE",
                                      "reason": gpu.get("reason")}

    # 4. SDK identity --------------------------------------------------------
    identity = sdk_identity
    if identity is None:
        try:
            identity = probe_sdk_identity(gpu=gpu)
        except Exception as exc:  # pragma: no cover - defensive
            identity = None
            report.detail["sdk_identity_error"] = str(exc)
    if identity is None:
        report.sdk_identity = "SDK_IDENTITY_NOT_ESTABLISHED"
        report.detail["sdk_identity"] = {"status": "SDK_IDENTITY_NOT_ESTABLISHED",
                                         "rejections": [{"code": "PROBE_FAILED"}]}
        evaluation = None
    else:
        try:
            evaluation = evaluate_identity(identity)
            report.sdk_identity = evaluation["status"]
            report.detail["sdk_identity"] = {
                "status": evaluation["status"],
                "accepted": evaluation["accepted"],
                "target": evaluation["target"],
                "identity_sha256": evaluation["identity_sha256"],
                "rejections": [r["code"] for r in evaluation["rejections"]],
                "identity": evaluation["identity"],
            }
        except Exception as exc:  # pragma: no cover - defensive
            evaluation = None
            report.sdk_identity = "SDK_IDENTITY_NOT_ESTABLISHED"
            report.detail["sdk_identity_error"] = str(exc)

    # 5. compatibility -------------------------------------------------------
    capacity = memory_module.hardware_capacity(gpu.get("vram_bytes"), gpu.get("arch"),
                                               source="gpu_probe")
    report.detail["hardware_capacity"] = capacity
    if not gpu.get("available"):
        report.compatibility = "NOT_ESTABLISHED"
    elif report.gpu_identity != "PASS":
        report.compatibility = "FAIL"
    elif capacity["vram_gib"] is not None and capacity["vram_gib"] < EXPECTED_MIN_VRAM_GIB:
        report.compatibility = "FAIL"
        report.detail["compatibility_error"] = {
            "code": "VRAM_BELOW_FLOOR",
            "vram_gib": capacity["vram_gib"],
            "floor_gib": EXPECTED_MIN_VRAM_GIB,
        }
    elif evaluation is None or not evaluation.get("accepted"):
        report.compatibility = "NOT_ESTABLISHED"
    else:
        report.compatibility = "PASS"

    # 6. solution table ------------------------------------------------------
    if solutions:
        try:
            table = load_solution_table(Path(solutions))
            summary = table_summary(table)
            report.detail["solution_table"] = {
                "source": summary["source"],
                "status": summary["status"],
                "entries": summary["entries"],
                "admitted_entries": summary["admitted_entries"],
                "with_signature_key": summary["with_signature_key"],
                "admission_codes": [item["code"] for item in summary["admissions"]],
                "note": "a non-empty table is not an admission",
            }
            if summary["status"] == "ABSENT":
                report.solution_table = "ABSENT"
            elif summary["status"] == "EMPTY":
                report.solution_table = "EMPTY"
            elif summary["admitted_entries"] > 0:
                report.solution_table = "PASS"
            else:
                report.solution_table = "LOADED_NOT_ADMITTED"
        except GuardError as exc:
            report.solution_table = "FAIL"
            report.detail["solution_table_error"] = exc.to_dict()
    else:
        report.solution_table = "NOT_CONFIGURED"

    # 7. numerical self-test (independent of dispatch) -----------------------
    if not gpu.get("available"):
        report.numerical_selftest = "NOT_ESTABLISHED"
        report.detail["selftest"] = {"status": "NOT_ESTABLISHED",
                                     "reason": "GPU_UNAVAILABLE",
                                     "dispatch_pass": "NOT_VERIFIED"}
    else:
        try:
            runner = selftest_runner or numerics_module.torch_cuda_runner(shape=(512, 512))
            result = numerics_module.selftest(runner, (512, 512), "bf16")
            report.numerical_selftest = result["verdict"]
            report.detail["selftest"] = result
        except Exception as exc:
            report.numerical_selftest = "NOT_ESTABLISHED"
            report.detail["selftest"] = {"status": "NOT_ESTABLISHED", "error": str(exc),
                                         "dispatch_pass": "NOT_VERIFIED"}

    # 8. dispatch ------------------------------------------------------------
    dispatch = dispatch_module.verify_dispatch_claims(receipt)
    report.detail["dispatch"] = dispatch
    status = dispatch["status"]
    if status == "ACTUAL_DISPATCH_VERIFIED":
        report.gemm_dispatch = "PASS"
    elif status in ("STOCK_FALLBACK_MASQUERADE", "DISPATCH_MISMATCH"):
        report.gemm_dispatch = "FAIL"
    elif status == "STOCK_ONLY_NO_OPTIMIZATION":
        report.gemm_dispatch = "STOCK_ONLY"
    else:
        report.gemm_dispatch = "NOT_VERIFIED"

    # 9. memory: capacity is recorded, profile is not established ------------
    memory_status = memory_module.evaluate_memory_status(hardware=capacity)
    report.memory_profile = memory_status["verdict"]
    report.detail["memory"] = memory_status

    # 10. product ------------------------------------------------------------
    report.product_qualified = "NOT_ESTABLISHED"
    report.detail["product"] = {
        "admission": PRODUCT_ADMISSION,
        "profile_enabled": False,
        "note": "health layers never add up to product admission; that gate is separate",
    }
    return report


def health_json(manifest: Path | None = None, solutions: Path | None = None,
                receipt: dict | None = None, **kwargs) -> dict:
    return health(manifest, solutions, receipt, **kwargs).to_dict()
