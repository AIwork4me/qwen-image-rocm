"""Assemble the R02 deliverables from raw gate output and the preinstall audit."""

import json
import os
import shutil
import sys
import time


def load_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def load_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def main():
    outdir = sys.argv[1]  # campaign/qir-xtx-1.1/environment
    gate_dir = sys.argv[2]  # gate output dir
    audit = load_json(os.path.join(outdir, "PREINSTALL_AUDIT.json"), {})
    load_json(os.path.join(gate_dir, "GPU_HEALTH.json"), {})
    checks = load_jsonl(os.path.join(gate_dir, "capability_checks.jsonl"))
    by_name = {c["check"]: c for c in checks}
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    lib = by_name.get("library_identity", {}).get("result") or {}
    versions = lib.get("versions", {})
    dev = by_name.get("device_enum", {}).get("result") or {}

    sdk_version = versions.get("dist:rocm-sdk-core") or versions.get("dist:rocm")
    hip_version = versions.get("hip_runtime")
    lock = {
        "schema": "qir-xtx-native-rocm102-environment-lock/1",
        "generated_at": now,
        "platform": "windows_native",
        "python_executable": sys.executable,
        "python_version": sys.version,
        "package_versions": {k.replace("dist:", ""): v for k, v in versions.items() if k.startswith("dist:")},
        "runtime_versions": {k: v for k, v in versions.items() if not k.startswith("dist:")},
        "rocm_sdk_version": sdk_version,
        "hip_runtime_version": hip_version,
        "torch_build": versions.get("dist:torch"),
        "rocblas_version": versions.get("rocblas"),
        "hipblaslt_version": versions.get("hipblaslt"),
        "miopen_version": versions.get("miopen"),
        "gpu": dev.get("device"),
        "device_count": dev.get("device_count"),
        "sdk_identity_established": bool(sdk_version),
        "os": audit.get("os"),
        "driver": (audit.get("gpu", {}).get("adapters") or [{}])[0],
        "install_method": "offline wheelhouse from https://stable.repo.amd.com/rocm/whl-next/ (rocm-sdk-core/libraries/device-gfx1100 10.2.0, torch 2.14.0+rocm10.2.0)",
    }
    with open(os.path.join(outdir, "NATIVE_ROCM102_ENVIRONMENT_LOCK.json"), "w", encoding="utf-8") as fh:
        json.dump(lock, fh, indent=1, ensure_ascii=False)

    dll = {
        "schema": "qir-xtx-loaded-library-identity/1",
        "generated_at": now,
        "platform": "windows_native",
        "torch_lib_dir": lib.get("torch_lib_dir"),
        "libraries": lib.get("libraries", []),
        "dispatch_module_list": (by_name.get("dispatch_observation", {}).get("result") or {}),
        "note": "SHA-256 of every ROCm DLL discoverable in the environment at gate time",
    }
    with open(os.path.join(outdir, "NATIVE_LOADED_DLL_IDENTITY.json"), "w", encoding="utf-8") as fh:
        json.dump(dll, fh, indent=1, ensure_ascii=False)

    def status(name):
        return by_name.get(name, {}).get("status", "NOT_EXECUTED")

    sdpa = (by_name.get("sdpa", {}).get("result") or {}).get("backends", {})
    bf16 = by_name.get("bf16_gemm", {}).get("result") or {}
    fp32 = by_name.get("rocblas_fp32", {}).get("result") or {}

    verdict = {
        "schema": "qir-xtx-gate-verdict/1",
        "work_package": "R02",
        "mission": "QIR-XTX-1.1",
        "generated_at": now,
        "platform": "windows_native",
        "requested_stack": "ROCM102_GFX1100_XTX",
        "actual_stack": (
            "ROCM%s_GFX1100_XTX" % str(sdk_version).replace(".", "") if sdk_version else "SDK_IDENTITY_NOT_ESTABLISHED"
        ),
        "rocm_sdk_version": sdk_version,
        "hip_runtime_version": hip_version,
        "sdk_identity_established": bool(sdk_version),
        "physical_gpu_verified": bool((dev.get("device") or {}).get("gcnArchName", "").startswith("gfx1100")),
        "gpu": dev.get("device"),
        "checks": {c["check"]: c["status"] for c in checks},
        "checks_executed": sum(1 for c in checks if c["status"] == "EXECUTED"),
        "checks_total": len(checks),
        "fp32_gemm_tflops": fp32.get("tflops"),
        "bf16_gemm_tflops": bf16.get("tflops"),
        "sdpa_backends": {k: v.get("status") for k, v in sdpa.items()},
        "rocblas_bf16_status": ((by_name.get("rocblas_bf16", {}).get("result") or {}).get("status")),
        "hipblaslt_bf16_status": ((by_name.get("hipblaslt_bf16", {}).get("result") or {}).get("status")),
        "tunableop": (by_name.get("tunableop", {}).get("result") or {}),
        "conv2d_status": (by_name.get("conv2d", {}).get("result") or {}).get("status"),
        "conv3d_status": (by_name.get("conv3d", {}).get("result") or {}).get("status"),
        "blockers": [],
        "notes": [],
    }
    if not sdk_version:
        verdict["blockers"].append("ROCm SDK identity not readable from installed distributions")
    if status("device_enum") != "EXECUTED":
        verdict["blockers"].append("HIP device enumeration failed")
    if status("small_kernel") != "EXECUTED":
        verdict["blockers"].append("HIP kernel execution failed")
    if status("h2d_d2h") != "EXECUTED":
        verdict["blockers"].append("H2D/D2H roundtrip failed")
    for be, st in verdict["sdpa_backends"].items():
        if st != "EXECUTED":
            verdict["notes"].append("SDPA backend %s: %s" % (be, st))

    qualified = (
        verdict["sdk_identity_established"]
        and verdict["physical_gpu_verified"]
        and status("device_enum") == "EXECUTED"
        and status("small_kernel") == "EXECUTED"
        and status("h2d_d2h") == "EXECUTED"
    )
    verdict["gate"] = "NATIVE_ROCM102_ENVIRONMENT_QUALIFIED" if qualified else "NATIVE_ROCM102_GATE_PARTIAL"
    verdict["next"] = (
        "R04 single-track readiness: Windows Native may start lawful ROCm 10.2 experiments; "
        "WSL2 remains pending, so no cross-platform performance claim is permitted"
    )
    with open(os.path.join(outdir, "R02_GATE_VERDICT.json"), "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=1, ensure_ascii=False)

    src_csv = os.path.join(gate_dir, "CAPABILITY_MATRIX.csv")
    if os.path.exists(src_csv):
        shutil.copyfile(src_csv, os.path.join(outdir, "NATIVE_CAPABILITY_MATRIX.csv"))

    print(
        json.dumps(
            {
                "sdk": sdk_version,
                "hip": hip_version,
                "gate": verdict["gate"],
                "executed": verdict["checks_executed"],
                "total": verdict["checks_total"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
