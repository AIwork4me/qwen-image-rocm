"""Physical GPU tests for the QIR21 exact GEMM dispatcher (skipped on CPU)."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")


def _gpu_ok():
    if not torch.cuda.is_available():
        return False
    p = torch.cuda.get_device_properties(0)
    return p.gcnArchName.split(":")[0] == "gfx1100" and 51e9 < p.total_memory < 52e9


pytestmark = pytest.mark.skipif(not _gpu_ok(), reason="requires gfx1100 48GiB W7900")


def _hash(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def test_activation_selftest_and_unknown_shape():
    from src import gemm_dispatch

    st = gemm_dispatch.enable_exact_gemm(mode="on")
    assert st.enabled, st.reason
    checks = st.selftest["bitwise"]["checks"]
    assert checks["qualified_4096x4096x4096"]["bitwise"]
    assert checks["unknown_12345x37x37"]["bitwise"]
    rb = gemm_dispatch.rollback("test")
    assert rb.state in ("TAINTED", "SAFE_FALLBACK")
    import torch.cuda.tunable as tunable

    assert not tunable.is_enabled()


def test_fresh_worker_is_stock_and_writes_no_cache(tmp_path):
    script = ROOT / "scripts" / "health_check.py"
    env = dict(**__import__("os").environ)
    env.pop("PYTORCH_TUNABLEOP_ENABLED", None)
    cp = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "off",
            "--skip-vae",
            "--out",
            str(tmp_path / "h.json"),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
    )
    assert cp.returncode == 0
    assert not list(tmp_path.glob("tunableop_results*.csv"))
