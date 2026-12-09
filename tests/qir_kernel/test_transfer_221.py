"""CPU-only regression for the 2.2.1 deployment and startup contract."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2] / "delivery/qir-kernel-2.1"
SPEC = importlib.util.spec_from_file_location("qir_deployment", PKG / "scripts/deployment.py")
dep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dep)


@pytest.fixture
def layout(tmp_path, monkeypatch):
    monkeypatch.delenv("QIR20_EXACT_GEMM", raising=False)
    source = tmp_path / "package"
    node = source / "integrations/comfyui/qir21_dispatch"
    node.mkdir(parents=True)
    file = node / "__init__.py"
    file.write_text("# fixture\n")
    rel = str(file.relative_to(source))
    manifest = {"file_count": 1, "sha256": {rel: hashlib.sha256(file.read_bytes()).hexdigest()}}
    (source / dep.MANIFEST).write_text(json.dumps(manifest))
    comfy = tmp_path / "ComfyUI"
    (comfy / "custom_nodes").mkdir(parents=True)
    return source, tmp_path / "installed", comfy


def test_install_idempotent_and_owned_rollback(layout):
    source, dest, comfy = layout
    dep.install(source, dest, comfy)
    dep.install(source, dest, comfy)
    link = comfy / "custom_nodes/qir21_dispatch"
    assert link.is_symlink()
    user = dest / "user.txt"
    user.write_text("keep")
    dep.rollback(dest, comfy)
    dep.rollback(dest, comfy)
    assert not link.is_symlink()
    assert user.read_text() == "keep"
    assert dest.is_dir()


@pytest.mark.parametrize(
    "mutation", ["missing_manifest", "tampered", "legacy", "foreign_node", "dest"]
)
def test_refusal_before_copy(layout, mutation):
    source, dest, comfy = layout
    link = comfy / "custom_nodes/qir21_dispatch"
    if mutation == "missing_manifest":
        (source / dep.MANIFEST).unlink()
    elif mutation == "tampered":
        (source / "integrations/comfyui/qir21_dispatch/__init__.py").write_text("changed")
    elif mutation == "legacy":
        (comfy / "custom_nodes/qir20_exact_gemm").mkdir()
    elif mutation == "foreign_node":
        link.mkdir()
    else:
        dest.mkdir()
        (dest / "user.txt").write_text("keep")
    with pytest.raises(ValueError):
        dep.install(source, dest, comfy)
    if mutation == "dest":
        assert (dest / "user.txt").read_text() == "keep"
    else:
        assert not dest.exists()
    if mutation == "foreign_node":
        assert link.is_dir() and not link.is_symlink()


def test_rollback_refuses_foreign_link(layout):
    source, dest, comfy = layout
    dep.install(source, dest, comfy)
    link = comfy / "custom_nodes/qir21_dispatch"
    link.unlink()
    link.symlink_to(source)
    with pytest.raises(ValueError):
        dep.rollback(dest, comfy)
    assert link.is_symlink()


def test_copy_failure_leaves_no_package(layout, monkeypatch):
    source, dest, comfy = layout

    def fail(*args, **kwargs):
        raise OSError("injected copy failure")

    monkeypatch.setattr(dep.shutil, "copy2", fail)
    with pytest.raises(OSError):
        dep.install(source, dest, comfy)
    assert not dest.exists()
    assert not (comfy / "custom_nodes/qir21_dispatch").exists()
    assert not list(dest.parent.glob(".qir21-stage-*"))


def test_link_failure_retains_inert_package(layout, monkeypatch):
    source, dest, comfy = layout

    def fail(*args, **kwargs):
        raise OSError("injected link failure")

    monkeypatch.setattr(Path, "symlink_to", fail)
    with pytest.raises(OSError):
        dep.install(source, dest, comfy)
    assert dest.is_dir()
    assert not (comfy / "custom_nodes/qir21_dispatch").exists()
    assert dep.verify(dest) == dep.verify(source)


@pytest.mark.parametrize("managed,enabled,tainted,expected", [
    ("0", False, False, 1),
    ("1", False, False, 78),
    ("1", True, True, 78),
    ("1", True, False, 0),
])
def test_startup_refusal_and_retirement(tmp_path, managed, enabled, tainted, expected):
    adapter = PKG / "integrations/comfyui/qir21_dispatch/__init__.py"
    code = f"""
import runpy, sys, types
src = types.ModuleType("src")
st = types.SimpleNamespace(enabled={enabled!r}, process_tainted={tainted!r},
    state="ACTIVE", reason_code="TEST", csv_sha256="test", to_dict=lambda: {{}})
vae = types.SimpleNamespace(enabled=False, state="DISABLED", reason_code="OFF",
    to_dict=lambda: {{}})
src.gemm_dispatch = types.SimpleNamespace(auto_activate=lambda: st, status=lambda: st)
src.vae_dispatch = types.SimpleNamespace(auto_activate=lambda: vae, status=lambda: vae)
sys.modules["src"] = src
runpy.run_path({str(adapter)!r})
"""
    receipt = tmp_path / "startup.json"
    env = {
        **os.environ, "QIR21_DEDICATED_WORKER": managed,
        "QIR21_EXACT_GEMM": "on", "QIR21_VAE_CONV2D": "off",
        "QIR21_STARTUP_RECEIPT": str(receipt),
    }
    cp = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert cp.returncode == expected, cp.stdout + cp.stderr
    assert receipt.exists() == (expected == 0)
    if receipt.exists():
        data = json.loads(receipt.read_text())
        assert data["actual_dispatch"] == "NOT_OBSERVED"
        assert data["tainted"] is False


def test_package_health_cpu():
    cp = subprocess.run(
        [sys.executable, str(PKG / "scripts/health_check.py"), "--mode", "package"],
        capture_output=True, text=True,
    )
    assert cp.returncode == 0, cp.stdout + cp.stderr
    data = json.loads(cp.stdout)
    assert data["status"]["package_integrity_valid"]
    assert data["status"]["actual_gemm_dispatch_verified"] is None
    assert data["status"]["product_qualified"] is False
