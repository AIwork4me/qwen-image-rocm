"""Physical GPU test for the guarded singleton VAE Conv2D specialization."""

import os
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
    return p.gcnArchName.split(":")[0] == "gfx1100"


pytestmark = pytest.mark.skipif(not _gpu_ok(), reason="requires gfx1100")


def test_singleton_conv3d_conv2d_bitwise():
    comfy = os.environ.get("QIR21_COMFYUI_DIR", "/work/qir21/ComfyUI")
    if not Path(comfy).exists():
        pytest.skip("ComfyUI tree not available")
    sys.path.insert(0, comfy)
    try:
        from comfy.ldm.wan.vae import CausalConv3d
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"ComfyUI VAE import unavailable: {exc}")
    from src import vae_dispatch

    torch.manual_seed(2026)
    m = CausalConv3d(8, 8, 3, padding=1).to("cuda", torch.bfloat16)
    x = torch.randn((1, 8, 1, 16, 16), device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        stock = m(x).clone()
    st = vae_dispatch.enable_vae_conv2d("on")
    assert st.enabled, st.reason
    with torch.inference_mode():
        cand = m(x).clone()
    vae_dispatch.uninstall()
    assert torch.equal(stock, cand)


def test_t2_falls_back_without_error():
    comfy = os.environ.get("QIR21_COMFYUI_DIR", "/work/qir21/ComfyUI")
    if not Path(comfy).exists():
        pytest.skip("ComfyUI tree not available")
    sys.path.insert(0, comfy)
    try:
        from comfy.ldm.wan.vae import CausalConv3d
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"ComfyUI VAE import unavailable: {exc}")
    from src import vae_dispatch

    torch.manual_seed(7)
    m = CausalConv3d(8, 8, 3, padding=1).to("cuda", torch.bfloat16)
    x = torch.randn((1, 8, 2, 16, 16), device="cuda", dtype=torch.bfloat16)
    st = vae_dispatch.enable_vae_conv2d("on")
    assert st.enabled
    with torch.inference_mode():
        y = m(x)  # T=2 uses the original Conv3D path
    vae_dispatch.uninstall()
    assert tuple(y.shape) == (1, 8, 2, 16, 16)
