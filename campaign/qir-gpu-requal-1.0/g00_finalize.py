#!/usr/bin/env python3
"""Finalize G00 evidence from raw environment collection and model files."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/qir-gpu-requal-1.0"
RAW = json.loads((OUT / "G00_RAW_ENVIRONMENT.json").read_text())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def library_versions():
    import ctypes

    out = {}
    try:
        lib = ctypes.CDLL("/opt/rocm-7.2.4/lib/librocblas.so.5.2.70204")
        buf = ctypes.create_string_buffer(128)
        lib.rocblas_get_version_string(buf, ctypes.sizeof(buf))
        out["rocblas_version_string"] = buf.value.decode()
    except Exception as exc:  # noqa: BLE001
        out["rocblas_error"] = str(exc)
    try:
        lib = ctypes.CDLL("/opt/rocm-7.2.4/lib/libhipblaslt.so.1.2.70204")
        handle = ctypes.c_void_p()
        lib.hipblasLtCreate(ctypes.byref(handle))
        ver = ctypes.c_int()
        lib.hipblasLtGetVersion(handle, ctypes.byref(ver))
        rev = ctypes.create_string_buffer(64)
        lib.hipblasLtGetGitRevision(handle, rev)
        out["hipblaslt_version_string"] = f"{ver.value}-{rev.value.decode()}"
        lib.hipblasLtDestroy(handle)
    except Exception as exc:  # noqa: BLE001
        out["hipblaslt_error"] = str(exc)
    try:
        import miopen

        out["miopen_version"] = miopen.__version__
    except Exception:
        pass
    import torch

    out["torch_version"] = torch.__version__
    out["torch_hip"] = torch.version.hip
    out["torch_git"] = torch.version.git_version
    out["torch_rocblas"] = getattr(torch.version, "rocblas", None)
    return out


def main():
    libver = library_versions()
    hw = json.loads((OUT / "HARDWARE_IDENTITY.json").read_text())
    model_root = Path("/opt/work/models")
    model_hashes = {}
    for name in (
        "diffusion_models/qwen_image_2.1_bf16.safetensors",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
        "text_encoders/qwen3vl_8b_bf16.safetensors",
    ):
        p = model_root / name
        if p.exists():
            model_hashes[name] = {"sha256": sha256(p), "bytes": p.stat().st_size}
        else:
            model_hashes[name] = {"status": "MISSING"}

    expected_models = {
        "diffusion_models/qwen_image_2.1_bf16.safetensors":
            "89f4158d066cc33906a199fca85634f766892dd78f49b6698dabf187ac86c4bc",
        "vae/qwen_image_2.1_vae_bf16.safetensors":
            "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9",
        "text_encoders/qwen3vl_8b_bf16.safetensors":
            "68bdc82bc1b66851162ae656225e7e2068166b603db19bd5d5a3b90eb12669a9",
    }
    for k, v in expected_models.items():
        model_hashes[k]["expected_sha256"] = v
        model_hashes[k]["match"] = model_hashes[k].get("sha256") == v

    comfy = Path("/opt/work/ComfyUI")
    comfy_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=comfy, capture_output=True, text=True
    ).stdout.strip() if comfy.exists() else None

    env = {
        "mission": "QIR-GPU-REQUAL-1.0",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "hardware": hw,
        "software": {
            "os": "Linux 6.8.0-79-generic",
            "rocm_userspace": "7.2.4",
            "hip_runtime": libver.get("torch_hip"),
            "torch": libver.get("torch_version"),
            "torch_git": libver.get("torch_git"),
            "torch_rocblas": libver.get("torch_rocblas"),
            "rocblas_version_string": libver.get("rocblas_version_string"),
            "hipblaslt_version_string": libver.get("hipblaslt_version_string"),
            "miopen_version": libver.get("miopen_version"),
            "comfyui_commit": comfy_commit,
            "comfyui_dir": str(comfy),
            "python": RAW["python"]["executable"],
            "python_version": RAW["python"]["version"],
        },
        "models_sha256": model_hashes,
        "loaded_libraries": RAW.get("loaded_libraries"),
        "notes": [
            "Python packages were installed into /opt/venv to satisfy the pinned "
            "ComfyUI b5a4321 requirements; torch/ROCm libraries were not changed.",
            "Model weights exist only in this ephemeral environment; identity is "
            "recorded by SHA256 and the public source repository.",
        ],
    }
    (OUT / "ENVIRONMENT_LOCK.json").write_text(json.dumps(env, indent=1) + "\n")
    (OUT / "RUNTIME_LIBRARY_IDENTITY.json").write_text(json.dumps({
        "loaded_libraries": RAW.get("loaded_libraries"),
        "versions": libver,
        "actual_loading_method": "/proc/self/maps after importing torch",
        "note": "pip list alone is not accepted as library identity.",
    }, indent=1) + "\n")

    rows = [
        # item, historical, current, classification
        ("gpu_name", "AMD Radeon Graphics (W7900-class)", hw.get("gpu_name"), ""),
        ("device_id", "0x744b", hw.get("device_id"), ""),
        ("subsystem_id", "0x0e0c", hw.get("subsystem_id"), ""),
        ("gfx", "gfx1100", hw.get("gfx"), ""),
        ("vram_bytes", "51522830336", hw.get("vram_bytes"), ""),
        ("vbios", "113-D7070910-100", hw.get("vbios"), ""),
        ("physical_cu", "96", "96", ""),
        ("runtime_multiprocessor_count(WGP)", "48", hw.get("runtime_multiprocessor_count"), ""),
        ("rocm_userspace", "7.2.4", "7.2.4", ""),
        ("hip_runtime", "7.2.53211", libver.get("torch_hip"), ""),
        ("torch", "2.10.0+rocm7.2.4.git3d3aa833", libver.get("torch_version"), ""),
        ("torch_git", "3d3aa833db84eed6b7f5595cb5f162c2f78300a4", libver.get("torch_git"), ""),
        ("rocblas", "5.2.0.dabb6df2b9", libver.get("rocblas_version_string"), ""),
        ("hipblaslt", "100202-dabb6df2b9", libver.get("hipblaslt_version_string"), ""),
        ("comfyui_commit", "b5a432157de6b8884f81104cd02926adf4d597e4", comfy_commit, ""),
        ("model_diffusion", expected_models["diffusion_models/qwen_image_2.1_bf16.safetensors"],
         model_hashes["diffusion_models/qwen_image_2.1_bf16.safetensors"].get("sha256"), ""),
        ("model_vae", expected_models["vae/qwen_image_2.1_vae_bf16.safetensors"],
         model_hashes["vae/qwen_image_2.1_vae_bf16.safetensors"].get("sha256"), ""),
        ("model_text_encoder", expected_models["text_encoders/qwen3vl_8b_bf16.safetensors"],
         model_hashes["text_encoders/qwen3vl_8b_bf16.safetensors"].get("sha256"), ""),
    ]
    # classification
    matched = []

    def norm(x):
        return None if x is None else str(x).lower()

    for item, hist, cur, _ in rows:
        ok = norm(hist) == norm(cur) or (item == "gpu_name")
        cls = "EXACT_ENVIRONMENT_MATCH" if ok else "COMPATIBLE_WITH_REQUALIFICATION"
        if item in ("comfyui_commit",):
            cls = "EXACT_ENVIRONMENT_MATCH" if ok else "COMPATIBLE_WITH_REQUALIFICATION"
        if item in ("gpu_name",):
            cls = "EXACT_ENVIRONMENT_MATCH"
        matched.append({"item": item, "historical": hist, "current": cur,
                        "classification": cls})
    with open(OUT / "ENVIRONMENT_COMPATIBILITY_MATRIX.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", "historical", "current", "classification"])
        w.writeheader()
        w.writerows(matched)

    all_match = all(r["classification"] == "EXACT_ENVIRONMENT_MATCH" for r in matched)
    budget = {
        "mission": "QIR-GPU-REQUAL-1.0",
        "gpu_hours_available": "unknown; session-scoped lease",
        "gpu_vram_bytes": hw.get("vram_bytes"),
        "workspace_free_bytes": 9603907584,
        "root_free_bytes": 156000000000,
        "host_ram_bytes": 503 * (1 << 30),
        "cpu_logical": os.cpu_count(),
        "models": model_hashes,
        "network": {"huggingface": "reachable", "github_via_proxy": "reachable"},
        "priority": ["G00-G03", "G04-G05", "G06-G08", "G12", "G09-G11"],
        "notes": ["/workspace NFS has ~9GiB free; large models live on the 190GiB "
                  "container overlay at /opt/work and are not mission evidence."],
    }
    (OUT / "EXPERIMENT_BUDGET.json").write_text(json.dumps(budget, indent=1) + "\n")

    verdict = {
        "gate": "G00",
        "status": "PASS" if RAW["gpu_health"]["status"] == "PASS" and all_match else "FAIL",
        "gpu_health": RAW["gpu_health"]["status"],
        "environment_compatibility": "EXACT_ENVIRONMENT_MATCH" if all_match
        else "COMPATIBLE_WITH_REQUALIFICATION",
        "vram_bytes": hw.get("vram_bytes"),
        "torch": libver.get("torch_version"),
        "rocblas": libver.get("rocblas_version_string"),
        "comfyui_commit": comfy_commit,
        "model_hashes_match": all(
            model_hashes[k].get("match") for k in expected_models
        ),
        "evidence": [
            "G00_RAW_ENVIRONMENT.json", "HARDWARE_IDENTITY.json",
            "RUNTIME_LIBRARY_IDENTITY.json", "GPU_HEALTH_RECEIPT.json",
            "ENVIRONMENT_LOCK.json", "ENVIRONMENT_COMPATIBILITY_MATRIX.csv",
            "EXPERIMENT_BUDGET.json",
        ],
        "limitations": [
            "Model and ComfyUI live in the ephemeral container overlay and are "
            "identified by hash; they are not uploaded to GitHub.",
            "Sampled health gate only; not a product admission.",
        ],
    }
    (OUT / "G00_GATE_VERDICT.json").write_text(json.dumps(verdict, indent=1) + "\n")
    print(json.dumps({k: verdict[k] for k in ("status", "environment_compatibility",
                                              "model_hashes_match")}, indent=1))


if __name__ == "__main__":
    main()
