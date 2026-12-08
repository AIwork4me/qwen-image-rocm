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
