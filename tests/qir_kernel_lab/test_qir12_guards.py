"""CPU-only QIR12 safety-policy tests; physical GPU validation is separate."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = (
    Path(__file__).resolve().parents[2]
    / "integrations/comfyui/qir12_lab/guards.py"
)
SPEC = importlib.util.spec_from_file_location("qir12_guards", PATH)
guards = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guards)


class Tensor:
    def __init__(self, shape=(1, 2, 1, 4, 4), dtype="bf16", device=None):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = device or SimpleNamespace(type="cuda", index=0)


class Parameter(Tensor):
    pass


def fixture():
    x = Tensor()
    conv = SimpleNamespace(
        weight=Parameter(), bias=Parameter((2,)), padding=(0, 1, 1),
        _padding=0, padding_mode="zeros", training=False, comfy_cast_weights=False,
        weight_function=[], bias_function=[],
    )
    torch = SimpleNamespace(
        Tensor=Tensor, nn=SimpleNamespace(Parameter=Parameter), bfloat16="bf16",
        version=SimpleNamespace(hip="7.2"), is_grad_enabled=lambda: False,
    )
    return conv, x, torch


def test_single_frame_research_guard_accepts_plain_bf16():
    conv, x, torch = fixture()
    assert guards.singleton_conv2d_eligible(conv, x, None, None, None, torch)


@pytest.mark.parametrize("field,value", [
    ("training", True), ("comfy_cast_weights", True),
    ("weight_function", [object()]), ("bias_function", [object()]),
    ("_padding", 2), ("padding", (1, 1, 1)), ("padding_mode", "reflect"),
    ("weight", Parameter((2, 2, 3, 3, 3))),
    ("weight", Parameter(dtype="fp32")),
    ("weight", Parameter(device=SimpleNamespace(type="cuda", index=1))),
    ("weight", None),
])
def test_conv_guard_rejects_unsupported_semantics(field, value):
    conv, x, torch = fixture()
    setattr(conv, field, value)
    assert not guards.singleton_conv2d_eligible(conv, x, None, None, None, torch)


def test_conv_guard_rejects_cache_multiframe_cpu_grad_and_non_hip():
    conv, x, torch = fixture()
    assert not guards.singleton_conv2d_eligible(conv, x, x, None, None, torch)
    assert not guards.singleton_conv2d_eligible(conv, x, None, [], 0, torch)
    assert not guards.singleton_conv2d_eligible(conv, Tensor((1, 2, 2, 4, 4)),
                                                None, None, None, torch)
    assert not guards.singleton_conv2d_eligible(
        conv, Tensor(device=SimpleNamespace(type="cpu", index=0)), None, None, None, torch
    )
    torch.is_grad_enabled = lambda: True
    assert not guards.singleton_conv2d_eligible(conv, x, None, None, None, torch)
    torch.is_grad_enabled = lambda: False
    torch.version.hip = None
    assert not guards.singleton_conv2d_eligible(conv, x, None, None, None, torch)


def test_fused_eviction_fails_before_mutation():
    guards.allow_fused_eviction(False)
    with pytest.raises(RuntimeError, match="disabled"):
        guards.allow_fused_eviction(True)


def test_vram_counter_rejects_wrong_or_unknown_device(tmp_path):
    a = tmp_path / "0000:23:00.0" / "mem_info_vram_used"
    b = tmp_path / "0000:24:00.0" / "mem_info_vram_used"
    for p in (a, b):
        p.parent.mkdir()
        p.write_text("123")
    assert guards.vram_counter_path("0000:23:00.0", sysfs_root=tmp_path) == str(a)
    assert guards.vram_counter_path("0000:23:00.0", str(a), tmp_path) == str(a)
    assert guards.vram_counter_path("0000:23:00.0", str(b), tmp_path) is None
    assert guards.vram_counter_path("0000:25:00.0", sysfs_root=tmp_path) is None
    assert guards.vram_counter_path("card1", sysfs_root=tmp_path) is None
