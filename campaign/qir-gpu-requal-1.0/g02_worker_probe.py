#!/usr/bin/env python3
"""G02: owned-worker lifecycle, actual dispatch and generation receipt.

Runs worker.py from the installed package, waits for the activation receipt,
performs a real ComfyUI generation over HTTP, records evidence, then sends
SIGINT to the owned launcher and verifies the child it created is gone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
import comfyui_client as cc  # noqa: E402

INSTALL = Path(os.environ.get("QIR21_INSTALL_DIR", "/opt/work/qir-install-g02"))
COMFY = Path(os.environ.get("QIR21_COMFYUI_DIR", "/opt/work/ComfyUI_g02"))
PYTHON = os.environ.get("QIR21_PYTHON", "/opt/venv/bin/python3")
OUT = ROOT / "reports/qir-gpu-requal-1.0"
RAW = ROOT / "bench/results/qir-gpu-requal-1.0"
OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def wait_http(base: str, timeout: float) -> float:
    import requests

    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            requests.get(f"{base}/system_stats", timeout=5).json()
            return time.time() - t0
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    raise TimeoutError("HTTP readiness timeout")


def child_alive(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def stop_owned(launcher: subprocess.Popen, child_pid: int | None) -> dict:
    result = {"launcher_pid": launcher.pid, "child_pid": child_pid}
    if launcher.poll() is None:
        launcher.send_signal(signal.SIGINT)
    try:
        result["launcher_exit"] = launcher.wait(timeout=30)
    except subprocess.TimeoutExpired:
        launcher.kill()
        result["launcher_exit"] = launcher.wait(timeout=10)
        result["launcher_killed"] = True
    if child_pid:
        deadline = time.time() + 20
        while time.time() < deadline and child_alive(child_pid):
            time.sleep(0.2)
        result["child_gone"] = not child_alive(child_pid)
        if child_alive(child_pid):
            try:
                os.kill(child_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            time.sleep(2)
            result["child_gone_after_sigterm"] = not child_alive(child_pid)
    return result


def run(
    name: str,
    mode: str,
    port: int,
    *,
    width: int = 512,
    height: int = 512,
    steps: int = 8,
    seed: int = 42,
    prompt: str = "A red apple on a wooden table, studio light",
    oracle_tag: str | None = None,
    extra_env: dict | None = None,
    expect_start: bool = True,
    startup_timeout: float = 300,
    cond_path: str = "",
    latent_path: str = "",
) -> dict:
    base = f"http://127.0.0.1:{port}"
    log_path = RAW / f"g02_{name}_worker.log"
    oracle_path = RAW / f"g02_{name}_oracle.jsonl"
    vae_path = RAW / f"g02_{name}_vae_receipts.jsonl"
    for p in (oracle_path, vae_path):
        p.unlink(missing_ok=True)
    env = dict(os.environ)
    env.pop("PYTORCH_TUNABLEOP_ENABLED", None)
    env.pop("PYTORCH_TUNABLEOP_TUNING", None)
    env["QIR21_INSTALL_DIR"] = str(INSTALL)
    env["QIR21_COMFYUI_DIR"] = str(COMFY)
    env["QIR21_VAE_RECEIPT"] = str(vae_path)
    if oracle_tag:
        env["LD_PRELOAD"] = str(INSTALL / "tools/dispatch_oracle/libqir_dispatch_oracle.so")
        env["QIR_ORACLE_LOG"] = str(oracle_path)
        env["QIR_ORACLE_TAG"] = oracle_tag
    if extra_env:
        env.update(extra_env)
    cmd = [PYTHON, str(INSTALL / "scripts/worker.py"), str(COMFY),
           "--mode", mode, "--port", str(port),
           "--startup-timeout", str(startup_timeout)]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=str(INSTALL), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    lines: list[str] = []
    receipt: dict | None = None

    def reader():
        nonlocal receipt
        for line in proc.stdout:
            lines.append(line)
            log.write(line)
            log.flush()
            if line.startswith("QIR21 ACTIVATION_ACCEPTED "):
                try:
                    receipt = json.loads(line.split(" ", 2)[2])
                except Exception:  # noqa: BLE001
                    pass

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    result = {
        "name": name, "mode": mode, "port": port,
        "command": cmd,
        "started_at": time.time(),
    }
    t0 = time.time()
    try:
        while time.time() - t0 < startup_timeout:
            if receipt is not None:
                break
            if proc.poll() is not None:
                break
            time.sleep(0.2)
        result["startup_seconds"] = round(time.time() - t0, 3)
        result["launcher_running"] = proc.poll() is None
        result["activation_receipt"] = receipt
        if not expect_start:
            try:
                result["launcher_exit"] = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                result["launcher_exit"] = proc.wait(timeout=10)
                result["failed_to_exit"] = True
            result["stdout_tail"] = "".join(lines[-40:])
            return result
        if receipt is None:
            raise RuntimeError("no startup receipt")
        result["http_ready_seconds"] = round(wait_http(base, 120), 3)
        # Model readiness and real generation.
        wf = cc.build_workflow(
            unet="qwen_image_2.1_bf16.safetensors",
            clip="qwen3vl_8b_bf16.safetensors",
            vae="qwen_image_2.1_vae_bf16.safetensors",
            prompt=prompt, negative="", width=width, height=height,
            steps=steps, seed=seed, sampler="euler", scheduler="simple", cfg=1.0,
        )
        if cond_path:
            for node in wf.values():
                if node["class_type"] == "CLIPTextEncode":
                    node["class_type"] = "QIRCondLoader"
                    node["inputs"] = {"cond_path": cond_path}
        if latent_path:
            for node in wf.values():
                if node["class_type"] == "EmptyLatentImage":
                    node["class_type"] = "QIRLatentLoader"
                    node["inputs"] = {"latent_path": latent_path}
        cc.preflight_workflow(base, wf)
        t1 = time.time()
        prompt_id = cc.post_prompt(base, wf)
        hist = cc.wait_for_result(base, prompt_id, timeout_s=1800)
        png = cc.fetch_image(base, hist)
        result["generation"] = {
            "prompt_id": prompt_id,
            "seconds": round(time.time() - t1, 3),
            "png_bytes": len(png),
            "png_sha256": sha_bytes(png),
            "width": width, "height": height, "steps": steps, "seed": seed,
            "sampler": "euler", "scheduler": "simple", "cfg": 1.0,
        }
        (RAW / f"g02_{name}.png").write_bytes(png)
        (RAW / f"g02_{name}_history.json").write_text(
            json.dumps(hist, indent=1)[:200000] + "\n")
        imports = [ln for ln in lines if "[qir21]" in ln]
        result["qir21_log"] = imports[-10:]
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["stop"] = stop_owned(proc, (receipt or {}).get("pid"))
        th.join(timeout=5)
        log.close()
    if oracle_path.exists():
        recs = []
        for line in oracle_path.read_text().splitlines():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        api = [r for r in recs if "api" in r]
        result["oracle"] = {
            "path": str(oracle_path),
            "sha256": sha_bytes(oracle_path.read_bytes()),
            "calls": len(api),
            "explicit_calls": sum(1 for r in api if r.get("algo") == 1),
            "default_calls": sum(1 for r in api if r.get("algo") == 0),
            "solution_indices": sorted({r.get("solution_index") for r in api
                                        if r.get("algo") == 1}),
        }
    if vae_path.exists():
        recs = []
        for line in vae_path.read_text().splitlines():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        result["vae"] = {
            "path": str(vae_path),
            "sha256": sha_bytes(vae_path.read_bytes()),
            "conv2d": sum(1 for r in recs if r.get("event") == "conv2d"),
            "fallbacks": sum(1 for r in recs if r.get("event") == "conv3d_fallback"),
        }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("mode", choices=("stock", "gemm", "vae", "combined"))
    ap.add_argument("--port", type=int, default=8201)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cond-path", default="")
    ap.add_argument("--latent-path", default="")
    args = ap.parse_args()
    res = run(args.name, args.mode, args.port, width=args.width, height=args.height,
              steps=args.steps, seed=args.seed,
              cond_path=args.cond_path, latent_path=args.latent_path,
              oracle_tag=f"g02-{args.name}" if args.mode in ("gemm", "combined") else None)
    path = OUT / f"G02_WORKER_{args.name}.json"
    path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res.get(k) for k in (
        "name", "mode", "startup_seconds", "http_ready_seconds", "error")}, indent=1))
    if res.get("generation"):
        print(json.dumps(res["generation"], indent=1))
    print(json.dumps({"oracle": res.get("oracle"), "vae": res.get("vae"),
                      "stop": res.get("stop")}, indent=1))


if __name__ == "__main__":
    main()
