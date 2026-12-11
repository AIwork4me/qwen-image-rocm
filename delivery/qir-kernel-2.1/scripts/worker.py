"""Start an owned, local ComfyUI worker; never terminate an external PID."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from deployment import verify

ROOT = Path(__file__).resolve().parents[1]


def stop_owned(child):
    """Stop only the child this launcher created (isolated session)."""
    if child.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(child.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        child.terminate()
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(child.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            child.kill()
        child.wait()


def _signal_exit(signum, frame):
    raise KeyboardInterrupt(f"launcher received signal {signum}")


def run_worker(comfy, mode, port, timeout):
    verify(ROOT)
    link = comfy / "custom_nodes/qir21_dispatch"
    target = ROOT / "integrations/comfyui/qir21_dispatch"
    if not link.is_symlink() or link.resolve() != target:
        raise ValueError("launch with the installed package; QIR21 node link must match")
    if any("qir20_exact_gemm" in p.name for p in link.parent.iterdir()):
        raise ValueError("legacy QIR2.0 node present")
    if not (comfy / "main.py").is_file():
        raise ValueError("ComfyUI main.py missing")
    with tempfile.TemporaryDirectory(prefix="qir21-worker-") as tmp:
        receipt = Path(tmp) / "startup.json"
        env = dict(os.environ)
        for key in (
            "PYTORCH_TUNABLEOP_ENABLED", "PYTORCH_TUNABLEOP_TUNING",
            "PYTORCH_TUNABLEOP_FILENAME", "PYTORCH_TUNABLEOP_RECORD_UNTUNED",
            "PYTORCH_TUNABLEOP_UNTUNED_FILENAME",
        ):
            if env.get(key):
                raise ValueError(f"external TunableOp configuration: {key}")
        env.update({
            "QIR21_DEDICATED_WORKER": "1",
            "QIR21_STARTUP_RECEIPT": str(receipt),
            "QIR21_EXACT_GEMM": "on" if mode in ("gemm", "combined") else "off",
            "QIR21_VAE_CONV2D": "on" if mode in ("vae", "combined") else "off",
            "QIR21_ALLOW_UNQUALIFIED": "0",
        })
        cmd = [sys.executable, str(comfy / "main.py"), "--listen", "127.0.0.1", "--port", str(port)]
        child = subprocess.Popen(cmd, cwd=comfy, env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                rc = child.poll()
                if rc is not None:
                    return rc if rc else 78
                if receipt.is_file():
                    data = json.loads(receipt.read_text())
                    if not (
                        data.get("pid") == child.pid
                        and data.get("gemm_enabled") == (env["QIR21_EXACT_GEMM"] == "on")
                        and data.get("vae_enabled") == (env["QIR21_VAE_CONV2D"] == "on")
                        and data.get("tainted") is False
                    ):
                        raise RuntimeError("startup receipt rejected")
                    print("QIR21 ACTIVATION_ACCEPTED " + json.dumps(data), flush=True)
                    # Not HTTP/model readiness; the caller must verify both separately.
                    return child.wait()
                time.sleep(0.1)
            raise TimeoutError("QIR21 startup receipt not observed")
        finally:
            stop_owned(child)


def main():
    signal.signal(signal.SIGTERM, _signal_exit)
    signal.signal(signal.SIGHUP, _signal_exit)
    ap = argparse.ArgumentParser()
    ap.add_argument("comfy", type=Path)
    ap.add_argument("--mode", choices=("stock", "gemm", "vae", "combined"), default="stock")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--startup-timeout", type=float, default=300)
    args = ap.parse_args()
    if not 1 <= args.port <= 65535 or not 0 < args.startup_timeout <= 1800:
        ap.error("invalid port or timeout")
    try:
        return run_worker(
            args.comfy.resolve(strict=True), args.mode, args.port, args.startup_timeout
        )
    except (OSError, ValueError, RuntimeError) as exc:
        ap.exit(78, f"Worker not admitted: {exc}\n")
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
