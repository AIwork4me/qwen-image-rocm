"""Conservative immutable package deployment; never overwrite a user's files."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "ARTIFACT_MANIFEST.json"
OWNER = ".qir21-install-owner.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("package root must be a real directory")
    p = root / MANIFEST
    if p.is_symlink() or not p.is_file():
        raise ValueError("manifest missing or unsafe")
    man = json.loads(p.read_text())
    entries = man["sha256"]
    if not entries or len(entries) != man["file_count"]:
        raise ValueError("empty or inconsistent manifest")
    for rel, expected in entries.items():
        path = Path(rel)
        if path.is_absolute() or ".." in path.parts or rel in (MANIFEST, OWNER):
            raise ValueError("invalid manifest path")
        file = root / path
        if file.resolve() != root.resolve() / path or file.is_symlink() or not file.is_file():
            raise ValueError(f"unsafe or missing managed file: {rel}")
        if digest(file) != expected:
            raise ValueError(f"hash mismatch: {rel}")
    return entries


def paths(dest, comfy):
    dest = dest.absolute()
    if dest.is_symlink() or dest.resolve() != dest:
        raise ValueError("destination must not traverse symlinks")
    if not dest.parent.is_dir():
        raise ValueError("destination parent must already exist")
    if comfy is None:
        return dest, None, None
    nodes = comfy.resolve(strict=True) / "custom_nodes"
    if not nodes.is_dir() or nodes.is_symlink():
        raise ValueError("custom_nodes must be a real directory")
    return dest, nodes / "qir21_dispatch", dest / "integrations/comfyui/qir21_dispatch"


def owned(dest, link):
    marker = dest / OWNER
    if marker.is_symlink() or not marker.is_file():
        return False
    record = json.loads(marker.read_text())
    return record == {
        "destination": str(dest),
        "link": str(link) if link else None,
        "manifest_sha256": digest(dest / MANIFEST),
    }


def install(source, dest, comfy=None):
    entries = verify(source)
    dest, link, target = paths(dest, comfy)
    # Serialize our own operations; never take ownership of unrelated files.
    fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if link:
            if any("qir20_exact_gemm" in p.name for p in link.parent.iterdir()):
                raise ValueError("legacy QIR2.0 node present; move it outside custom_nodes")
            if os.environ.get("QIR20_EXACT_GEMM", "off") not in ("off", "0", ""):
                raise ValueError("legacy QIR2.0 activation flag present")
            if os.path.lexists(link) and (
                not link.is_symlink() or Path(os.readlink(link)) != target
            ):
                raise ValueError("existing custom node is not owned; no overwrite")
        if os.path.lexists(dest):
            if not owned(dest, link) or verify(dest) != entries:
                raise ValueError("existing destination differs; choose a new versioned directory")
            if link and not os.path.lexists(link):
                link.symlink_to(target, target_is_directory=True)
            return
        if link and os.path.lexists(link):
            raise ValueError("orphaned link; inspect manually")
        stage = Path(tempfile.mkdtemp(prefix=".qir21-stage-", dir=dest.parent))
        published = False
        try:
            for rel in [*entries, MANIFEST]:
                target_file = stage / rel
                target_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / rel, target_file)
            verify(stage)
            (stage / OWNER).write_text(json.dumps({
                "destination": str(dest),
                "link": str(link) if link else None,
                "manifest_sha256": digest(stage / MANIFEST),
            }))
            if os.path.lexists(dest):
                raise ValueError("destination appeared during installation")
            stage.rename(dest)
            published = True
            if link:
                link.symlink_to(target, target_is_directory=True)
        except BaseException:
            if published:
                # Only remove our newly published immutable package on failure.
                # Keep it if the link was created, or the contents changed.
                if (not link or not os.path.lexists(link)) and owned(dest, link):
                    if verify(dest) == entries:
                        shutil.rmtree(dest)
            raise
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    finally:
        os.close(fd)


def rollback(dest, comfy=None):
    dest, link, target = paths(dest, comfy)
    fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if not link or not os.path.lexists(link):
            return
        if not owned(dest, link) or not link.is_symlink() or Path(os.readlink(link)) != target:
            raise ValueError("unowned custom node; refusing rollback")
        link.unlink()
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("operation", choices=("install", "rollback"))
    ap.add_argument("comfy", nargs="?", default=os.environ.get("QIR21_COMFYUI_DIR"))
    args = ap.parse_args()
    dest = Path(os.environ.get("QIR21_INSTALL_DIR", "/opt/qir-kernel-2.1"))
    comfy = Path(args.comfy) if args.comfy else None
    if os.environ.get("QIR21_PURGE") == "1" or os.environ.get("QIR21_WORKER_PIDFILE"):
        ap.error("automatic purge/PID termination unsupported; stop your own worker explicitly")
    try:
        if args.operation == "install":
            install(ROOT, dest, comfy)
        else:
            rollback(dest, comfy)
    except (OSError, ValueError, KeyError) as exc:
        ap.exit(6, f"QIR deployment refused: {exc}\n")
    print("QIR deployment complete; package retained; restart worker before use")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
