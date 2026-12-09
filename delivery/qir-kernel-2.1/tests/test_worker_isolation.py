"""Worker restart isolation is a CPU-orchestrated subprocess test."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_activation_process_exits_and_fresh_process_is_pristine(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a HIP GPU")
    code = (
        "import sys; sys.path.insert(0, %r);"
        "from src import gemm_dispatch;"
        "st = gemm_dispatch.enable_exact_gemm(mode='on', selftest=False);"
        "print(st.state)"
    ) % str(ROOT)
    env = dict(os.environ)
    env.pop("PYTORCH_TUNABLEOP_ENABLED", None)
    cp = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
    )
    assert cp.returncode == 0, cp.stderr[-1000:]
    assert "ACTIVE" in cp.stdout
    code2 = (
        "import sys, json; sys.path.insert(0, %r);"
        "from src import runtime_state;"
        "print(json.dumps(runtime_state.probe().to_dict()))"
    ) % str(ROOT)
    cp2 = subprocess.run(
        [sys.executable, "-c", code2],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
    )
    assert cp2.returncode == 0
    snap = json.loads(cp2.stdout.strip().splitlines()[-1])
    assert snap["enabled"] is False and snap["result_count"] == 0
    assert not list(tmp_path.glob("tunableop_results*.csv"))


def test_launcher_sigterm_stops_owned_child(tmp_path):
    """Regression: default SIGTERM must not orphan the ComfyUI child."""
    import signal
    import time

    comfy = tmp_path / "ComfyUI"
    (comfy / "custom_nodes").mkdir(parents=True)
    pidfile = tmp_path / "child.pid"
    (comfy / "main.py").write_text(
        "import os, pathlib, time\n"
        "pathlib.Path(os.environ['QIR_FAKE_PIDFILE']).write_text(str(os.getpid()))\n"
        "time.sleep(300)\n"
    )
    (comfy / "custom_nodes/qir21_dispatch").symlink_to(
        ROOT / "integrations/comfyui/qir21_dispatch", target_is_directory=True
    )
    env = dict(os.environ)
    env["QIR_FAKE_PIDFILE"] = str(pidfile)
    for key in ("PYTORCH_TUNABLEOP_ENABLED", "PYTORCH_TUNABLEOP_TUNING"):
        env.pop(key, None)
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts/worker.py"), str(comfy),
         "--mode", "stock", "--port", "8301", "--startup-timeout", "30"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        deadline = time.time() + 20
        while time.time() < deadline and not pidfile.exists():
            time.sleep(0.1)
            if proc.poll() is not None:
                break
        assert pidfile.exists(), proc.stdout.read()[-1000:]
        child = int(pidfile.read_text())
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=25) != 0
        deadline = time.time() + 10
        while time.time() < deadline and Path(f"/proc/{child}").exists():
            time.sleep(0.1)
        assert not Path(f"/proc/{child}").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
