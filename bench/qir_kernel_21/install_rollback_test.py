"""Q28 real installation / enable / generate / disable / rollback test.

Uses an isolated but real ComfyUI tree.  Every phase starts a fresh worker.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "delivery" / "qir-kernel-2.1"
SRC_COMFY = Path("/work/qir21/ComfyUI")
COMFY = Path("/work/qir21/rollback_comfy")
INSTALL = Path("/work/qir21/install")
PY = "/opt/work/venv/bin/python"

sys.path.insert(0, str(REPO))

from bench.qir_kernel_21 import compose  # noqa: E402


def run_generation(tag: str, env_extra: dict, out: Path) -> dict:
    env = dict(env_extra)
    env["QIR_PEAK_PATH"] = str(out / f"peak_{tag}.jsonl")
    server = compose.Server(8490, out / f"server_{tag}.log", env)
    server.start()
    try:
        ns = __import__("argparse").Namespace(
            width=512,
            height=512,
            steps=2,
            seed=42,
            prompt="p1-zh-scene",
            cond_path="/work/qir21/cond/p1-zh-scene.pt",
            unet=compose.MODELS["unet"],
            clip=compose.MODELS["clip"],
            vae=compose.MODELS["vae"],
            sampler="euler",
            scheduler="simple",
            cfg=1.0,
            timeout=900,
        )
        return compose.run_generation(ns, 8490, 42, out, tag, None, env["QIR_PEAK_PATH"])
    finally:
        server.stop()


def main() -> int:
    out = Path("/work/qir21/install_rollback")
    out.mkdir(parents=True, exist_ok=True)
    if COMFY.exists():
        shutil.rmtree(COMFY)
    subprocess.run(["git", "clone", "-q", str(SRC_COMFY), str(COMFY)], check=True)
    (COMFY / "extra_model_paths.yaml").write_text(
        "qir21:\n  base_path: /opt/work/models\n"
        "  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n  vae: vae\n"
    )
    if (COMFY / "custom_nodes" / "qir21_lab").exists():
        (COMFY / "custom_nodes" / "qir21_lab").unlink()
    (COMFY / "custom_nodes" / "qir21_lab").symlink_to(
        REPO / "bench" / "qir_kernel_21" / "instrumentation" / "qir21_lab"
    )
    compose.COMFY = COMFY
    env_install = dict(__import__("os").environ)
    env_install["QIR21_PYTHON"] = PY
    env_install["QIR21_INSTALL_DIR"] = str(INSTALL)
    inst = subprocess.run(
        ["bash", str(PKG / "scripts" / "install.sh"), str(COMFY)],
        capture_output=True,
        text=True,
        env=env_install,
    )
    (out / "install.log").write_text(inst.stdout + inst.stderr)
    if inst.returncode != 0:
        print("INSTALL_FAILED", inst.returncode)
        return 10
    stock = run_generation(
        "stock_before",
        {"QIR21_EXACT_GEMM": "off", "QIR21_VAE_CONV2D": "off"},
        out,
    )
    active = run_generation(
        "combined",
        {"QIR21_EXACT_GEMM": "on", "QIR21_VAE_CONV2D": "on"},
        out,
    )
    disabled = run_generation(
        "stock_after_disable",
        {"QIR21_EXACT_GEMM": "off", "QIR21_VAE_CONV2D": "off"},
        out,
    )
    rb = subprocess.run(
        ["bash", str(PKG / "scripts" / "rollback.sh"), str(COMFY)],
        capture_output=True,
        text=True,
        env=env_install,
    )
    (out / "rollback.log").write_text(rb.stdout + rb.stderr)
    after_rollback = run_generation(
        "stock_after_rollback",
        {"QIR21_EXACT_GEMM": "off", "QIR21_VAE_CONV2D": "off"},
        out,
    )
    hc = subprocess.run(
        [
            PY,
            str(INSTALL / "scripts" / "health_check.py"),
            "--mode",
            "off",
            "--skip-vae",
            "--out",
            str(out / "health_check_after_rollback.json"),
        ],
        capture_output=True,
        text=True,
        cwd=str(COMFY),
    )
    link_exists = (COMFY / "custom_nodes" / "qir21_dispatch").exists()
    result = {
        "install_rc": inst.returncode,
        "rollback_rc": rb.returncode,
        "link_exists_after_rollback": link_exists,
        "stock_before_pixel": stock["pixel_sha256"],
        "combined_pixel": active["pixel_sha256"],
        "stock_after_disable_pixel": disabled["pixel_sha256"],
        "stock_after_rollback_pixel": after_rollback["pixel_sha256"],
        "combined_pixel_exact_vs_stock": active["pixel_sha256"] == stock["pixel_sha256"],
        "disable_restores_pixel_exact": disabled["pixel_sha256"] == stock["pixel_sha256"],
        "rollback_restores_pixel_exact": after_rollback["pixel_sha256"] == stock["pixel_sha256"],
        "health_check_rc_after_rollback": hc.returncode,
        "health_check_result": json.loads((out / "health_check_after_rollback.json").read_text())
        if (out / "health_check_after_rollback.json").exists()
        else None,
        "stock": stock,
        "combined": active,
        "disabled": disabled,
        "after_rollback": after_rollback,
    }
    (out / "INSTALLATION_TEST_RESULTS.json").write_text(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("stock", "combined", "disabled", "after_rollback")
            },
            indent=1,
        )
    )
    (out / "ROLLBACK_TEST_RESULTS.json").write_text(json.dumps(result, indent=1))
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "install_rc",
                    "rollback_rc",
                    "combined_pixel_exact_vs_stock",
                    "disable_restores_pixel_exact",
                    "rollback_restores_pixel_exact",
                    "link_exists_after_rollback",
                )
            },
            indent=1,
        )
    )
    ok = (
        inst.returncode == 0
        and rb.returncode == 0
        and not link_exists
        and result["combined_pixel_exact_vs_stock"]
        and result["disable_restores_pixel_exact"]
        and result["rollback_restores_pixel_exact"]
        and hc.returncode == 0
    )
    return 0 if ok else 11


if __name__ == "__main__":
    raise SystemExit(main())
