"""``python -m qir_xtx.qualify`` -- qualification planner CLI (R01.7).

The runbook used to reference this module while it did not exist.  It now exists
with a real argument parser, parameter validation, explicit refusal without a
HIP device, and non-zero exit statuses.

Scope statement (also printed by ``--help``)
--------------------------------------------
This CLI validates *parameters and preconditions* and refuses to run when the
environment is not a delivery target.  It contains no runtime implementation,
so it cannot produce a Linux GPU qualification result; the success path returns
``QUALIFICATION_NOT_IMPLEMENTED`` (exit 10) rather than pretending to qualify.

Exit codes
----------
0   reserved for a real qualification result (unreachable in this build)
2   usage or parameter validation error
3   profile / solution table not admitted
4   GPU unavailable, or CPU device requested
5   SDK identity not established or not the target
6   numerical/dispatch qualification not exact (reserved)
10  qualification runtime not implemented
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import PRODUCT_ADMISSION, __version__
from .activation import load_profile_registry
from .identity import evaluate_identity, probe_sdk_identity
from .solutions import load_solution_table, table_summary

SCHEMA = "qir-xtx-qualification/2"

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_NOT_ADMITTED = 3
EXIT_NO_GPU = 4
EXIT_IDENTITY = 5
EXIT_NOT_EXACT = 6
EXIT_NOT_IMPLEMENTED = 10

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SHAPES = PACKAGE_ROOT / "configs" / "gemm_shapes.json"


class UsageError(Exception):
    def __init__(self, status: str, message: str, detail: dict | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.detail = detail or {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qir_xtx.qualify",
        description=(
            "QIR-XTX qualification planner (research engineering candidate, v%s). "
            "Validates shapes, profile, GPU presence, ROCm SDK identity and solution "
            "admission. It does NOT execute a Linux GPU qualification in this build."
        ) % __version__,
        epilog=(
            "exit codes: 0 reserved (no successful qualification exists in this build); "
            "2 usage/parameter error; 3 profile or solution table not admitted; "
            "4 GPU unavailable or --device cpu; 5 SDK identity not established or not "
            "the target; 6 numerical/dispatch not exact (reserved); 10 qualification "
            "runtime not implemented. Product admission: %s." % PRODUCT_ADMISSION
        ),
    )
    parser.add_argument("--shapes", default=None,
                        help="JSON shape file (default: configs/gemm_shapes.json)")
    parser.add_argument("--profile", default=None,
                        help="profile name from configs/profiles.json")
    parser.add_argument("--solutions", default=None,
                        help="solution registry CSV (signature-keyed)")
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto",
                        help="auto refuses without a HIP device; cpu always refuses")
    parser.add_argument("--out", default=None, help="write the JSON result to this path")
    return parser


def load_shapes(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise UsageError("SHAPES_NOT_FOUND", "shape file does not exist", {"path": str(path)})
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UsageError("SHAPES_UNREADABLE", "shape file is not valid JSON",
                         {"path": str(path), "error": str(exc)}) from exc
    shapes = data.get("shapes") if isinstance(data, dict) else None
    if not isinstance(shapes, list) or not shapes:
        raise UsageError("SHAPES_INVALID", "shape file must contain a non-empty shapes list",
                         {"path": str(path)})
    parsed = []
    for index, entry in enumerate(shapes):
        if not isinstance(entry, (list, tuple)) or len(entry) != 4:
            raise UsageError("SHAPES_INVALID", "each shape must be [M, N, K, role]",
                             {"index": index, "entry": entry})
        try:
            m, n, k = (int(entry[0]), int(entry[1]), int(entry[2]))
        except (TypeError, ValueError) as exc:
            raise UsageError("SHAPES_INVALID", "M/N/K must be integers",
                             {"index": index, "entry": entry}) from exc
        if min(m, n, k) <= 0:
            raise UsageError("SHAPES_INVALID", "M/N/K must be positive",
                             {"index": index, "entry": entry})
        role = str(entry[3]).strip()
        if not role:
            raise UsageError("SHAPES_INVALID", "role must not be empty",
                             {"index": index, "entry": entry})
        parsed.append({"M": m, "N": n, "K": k, "role": role})
    return parsed


def probe_gpu() -> dict:
    """Best-effort HIP device probe.  No device is a refusal, not a failure of the tool."""
    try:
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"available": False, "reason": f"torch import failed: {exc}"}
    try:
        if not torch.cuda.is_available():
            return {"available": False, "reason": "torch.cuda.is_available() is false"}
        props = torch.cuda.get_device_properties(0)
        return {
            "available": True,
            "name": props.name,
            "arch": getattr(props, "gcnArchName", None),
            "vram_gib": round(int(props.total_memory) / 2 ** 30, 2),
            "torch": torch.__version__,
            "hip": getattr(torch.version, "hip", None),
        }
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"available": False, "reason": f"GPU probe failed: {exc}"}


def probe_identity(gpu: dict) -> dict:
    return evaluate_identity(probe_sdk_identity(gpu=gpu))


def _result(status: str, code: int, **extra) -> dict:
    payload = {
        "schema": SCHEMA,
        "status": status,
        "exit_code": code,
        "claim": "NO_LINUX_GPU_QUALIFICATION_CLAIMED",
        "linux_gpu_qualified": False,
        "product_admission": PRODUCT_ADMISSION,
        "note": (
            "This CLI runs a CPU-stage qualification plan. It contains no runtime "
            "implementation and does not qualify a Linux GPU stack."
        ),
    }
    payload.update(extra)
    return payload


def run(args: argparse.Namespace) -> tuple[int, dict]:
    if args.device not in ("auto", "cpu"):
        return EXIT_USAGE, _result("DEVICE_INVALID", EXIT_USAGE,
                                   detail={"device": args.device})

    profile_spec = None
    registry = load_profile_registry()
    profiles = registry.get("profiles", {})
    if args.profile is not None:
        if args.profile not in profiles:
            return EXIT_USAGE, _result(
                "PROFILE_UNKNOWN", EXIT_USAGE, profile=args.profile,
                known_profiles=sorted(profiles),
                detail={"reason": "profile is not declared in configs/profiles.json"},
            )
        profile_spec = profiles[args.profile]

    shapes_path = Path(args.shapes) if args.shapes else DEFAULT_SHAPES
    try:
        shapes = load_shapes(shapes_path)
    except UsageError as exc:
        return EXIT_USAGE, _result(exc.status, EXIT_USAGE,
                                   detail={"message": exc.message, **exc.detail})
    shape_info = {"path": str(shapes_path), "count": len(shapes),
                  "roles": sorted({item["role"] for item in shapes})}

    if args.device == "cpu":
        return EXIT_NO_GPU, _result(
            "GPU_UNAVAILABLE", EXIT_NO_GPU,
            profile=args.profile, shapes=shape_info,
            detail={"reason": "--device cpu was requested; qualification requires a HIP device"},
        )

    gpu = probe_gpu()
    if not gpu.get("available"):
        return EXIT_NO_GPU, _result(
            "GPU_UNAVAILABLE", EXIT_NO_GPU,
            profile=args.profile, shapes=shape_info,
            detail={"reason": gpu.get("reason") or "no HIP device"},
        )

    identity = probe_identity(gpu)
    identity_summary = {
        "status": identity.get("status"),
        "accepted": identity.get("accepted"),
        "rejections": [r["code"] for r in identity.get("rejections", [])],
        "target": identity.get("target"),
        "observed_sdk": (identity.get("identity") or {}).get("rocm_sdk_version"),
        "observed_hip": (identity.get("identity") or {}).get("hip_runtime_version"),
    }
    if identity.get("status") != "SDK_IDENTITY_ESTABLISHED":
        return EXIT_IDENTITY, _result(
            "SDK_IDENTITY_NOT_ESTABLISHED", EXIT_IDENTITY,
            profile=args.profile, shapes=shape_info, gpu=gpu, sdk_identity=identity_summary,
            detail={"reason": "an established ROCm SDK identity is required for qualification"},
        )
    if not identity.get("accepted"):
        return EXIT_IDENTITY, _result(
            "SDK_IDENTITY_NOT_ACCEPTED", EXIT_IDENTITY,
            profile=args.profile, shapes=shape_info, gpu=gpu, sdk_identity=identity_summary,
            detail={"reason": "the observed SDK is not the delivery target"},
        )

    if args.solutions:
        table = load_solution_table(Path(args.solutions))
    else:
        table = {"status": "NOT_CONFIGURED", "entries": [], "source": None}
    summary = table_summary(table)
    if summary["admitted_entries"] == 0:
        return EXIT_NOT_ADMITTED, _result(
            "NO_ADMITTED_SOLUTION", EXIT_NOT_ADMITTED,
            profile=args.profile, shapes=shape_info, gpu=gpu, sdk_identity=identity_summary,
            solution_table={key: summary[key] for key in ("status", "entries", "admitted_entries")},
            detail={"reason": "a non-empty table is not an admission; no signature is admitted"},
        )

    if profile_spec is not None and (
            str(profile_spec.get("admission") or "") != "ADMITTED"
            or str(profile_spec.get("state") or "") == "TAINTED"):
        return EXIT_NOT_ADMITTED, _result(
            "PROFILE_NOT_ADMITTED", EXIT_NOT_ADMITTED,
            profile=args.profile, shapes=shape_info, gpu=gpu, sdk_identity=identity_summary,
            detail={"profile_state": profile_spec.get("state"),
                    "profile_admission": profile_spec.get("admission")},
        )

    return EXIT_NOT_IMPLEMENTED, _result(
        "QUALIFICATION_NOT_IMPLEMENTED", EXIT_NOT_IMPLEMENTED,
        profile=args.profile, shapes=shape_info, gpu=gpu, sdk_identity=identity_summary,
        detail={
            "reason": ("all preconditions passed, but this build has no qualification runtime "
                       "that can execute the GEMM shapes and verify dispatch"),
            "required_before_exit_0": [
                "experimental dispatch implementation on Linux and ROCm 10.2",
                "per-shape byte-exact comparison against stock",
                "observed dispatch receipts for every admitted signature",
                "performance and memory evidence recorded in the qualification artefact",
            ],
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code, payload = run(args)
    except Exception as exc:  # noqa: BLE001 - CLI boundary, never leak a traceback as success
        code, payload = EXIT_USAGE, _result(
            "UNEXPECTED_ERROR", EXIT_USAGE, detail={"error": str(exc), "type": type(exc).__name__}
        )
    text = json.dumps(payload, indent=1, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
