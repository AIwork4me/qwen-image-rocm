# ruff: noqa: E501, E702
#!/usr/bin/env python3
"""G02 deployment fault matrix (transactional, no overwrite of user files)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT / "delivery/qir-kernel-2.1"
OUT = ROOT / "reports/qir-gpu-requal-1.0"
sys.path.insert(0, str(DELIVERY / "scripts"))
import deployment  # noqa: E402


def fresh_comfy(base: Path, name="comfy"):
    comfy = base / name
    (comfy / "custom_nodes").mkdir(parents=True)
    (comfy / "main.py").write_text("# fake\n")
    return comfy


def pkg_copy(base: Path, name="pkg"):
    dest = base / name
    shutil.copytree(DELIVERY, dest)
    return dest


def rec(case, expected, ok, **kw):
    return {"case": case, "expected": expected,
            "status": "PASS" if ok else "FAIL", **kw}


def main():
    results = []
    root = Path(tempfile.mkdtemp(prefix="qir21-deploy-", dir="/opt/work"))
    try:
        # F01 clean install + F02 repeated + F03/F04 rollback
        c = fresh_comfy(root / "f01")
        d = root / "inst-f01"
        deployment.install(DELIVERY, d, c)
        link = c / "custom_nodes/qir21_dispatch"
        ok = link.is_symlink() and link.resolve() == (d / "integrations/comfyui/qir21_dispatch").resolve()
        results.append(rec("F01_clean_install", "installed+linked", ok,
                           link=str(link), dest_exists=d.is_dir()))
        deployment.install(DELIVERY, d, c)
        results.append(rec("F02_repeated_install", "idempotent", link.is_symlink()))
        deployment.rollback(d, c)
        results.append(rec("F03_rollback", "link removed, package retained",
                           not os.path.lexists(link) and d.is_dir()))
        deployment.rollback(d, c)
        results.append(rec("F04_repeated_rollback", "no-op success", True))

        # F05 missing manifest
        p = pkg_copy(root / "f05", "pkg"); (p / "ARTIFACT_MANIFEST.json").unlink()
        c = fresh_comfy(root / "f05")
        try:
            deployment.install(p, root / "d05", c); ok = False; err = ""
        except ValueError as exc:
            ok, err = True, str(exc)
        results.append(rec("F05_missing_manifest", "refuse", ok, error=err,
                           dest_exists=(root / "d05").exists()))

        # F06 tampered file
        p = pkg_copy(root / "f06", "pkg")
        victim = p / "scripts/health_check.py"
        victim.write_text(victim.read_text() + "\n# tamper\n")
        c = fresh_comfy(root / "f06")
        try:
            deployment.install(p, root / "d06", c); ok = False; err = ""
        except ValueError as exc:
            ok, err = True, str(exc)
        results.append(rec("F06_tampered_manifest", "refuse", ok, error=err))

        # F07 incomplete manifest count
        p = pkg_copy(root / "f07", "pkg")
        man = json.loads((p / "ARTIFACT_MANIFEST.json").read_text())
        man["file_count"] = man["file_count"] + 1
        (p / "ARTIFACT_MANIFEST.json").write_text(json.dumps(man))
        c = fresh_comfy(root / "f07")
        try:
            deployment.install(p, root / "d07", c); ok = False; err = ""
        except ValueError as exc:
            ok, err = True, str(exc)
        results.append(rec("F07_incomplete_manifest", "refuse", ok, error=err))

        # F08 user file at destination
        c = fresh_comfy(root / "f08")
        d = root / "d08"; d.mkdir(); (d / "user.txt").write_text("keep")
        try:
            deployment.install(DELIVERY, d, c); ok = False; err = ""
        except ValueError as exc:
            ok, err = True, str(exc)
        results.append(rec("F08_existing_user_destination", "refuse, keep user file",
                           ok and (d / "user.txt").read_text() == "keep", error=err))

        # F09 legacy qir20 node
        c = fresh_comfy(root / "f09"); (c / "custom_nodes/qir20_exact_gemm").mkdir()
        try:
            deployment.install(DELIVERY, root / "d09", c); ok = False; err = ""
        except ValueError as exc:
            ok, err = True, str(exc)
        results.append(rec("F09_legacy_qir20_node", "refuse", ok, error=err,
                           dest_exists=(root / "d09").exists()))

        # F10 unowned existing link
        c = fresh_comfy(root / "f10")
        other = root / "other-target"; other.mkdir()
        (c / "custom_nodes/qir21_dispatch").symlink_to(other, target_is_directory=True)
        try:
            deployment.install(DELIVERY, root / "d10", c); ok = False; err = ""
        except ValueError as exc:
            ok, err = True, str(exc)
        results.append(rec("F10_unowned_link", "refuse", ok, error=err))

        # F11 managed file modified, reinstall must not overwrite
        c = fresh_comfy(root / "f11"); d = root / "d11"
        deployment.install(DELIVERY, d, c)
        managed = d / "scripts/health_check.py"
        managed.write_text("# user modification\n")
        try:
            deployment.install(DELIVERY, d, c); ok = False; err = ""
        except ValueError as exc:
            ok, err = True, str(exc)
        results.append(rec("F11_managed_file_modified", "refuse, preserve modification",
                           ok and managed.read_text() == "# user modification\n", error=err))

        # F12 path with spaces
        c = fresh_comfy(root / "f12 space", "comfy space")
        d = root / "f12 dest space"
        try:
            deployment.install(DELIVERY, d, c); ok = (c / "custom_nodes/qir21_dispatch").is_symlink(); err = ""
        except Exception as exc:  # noqa: BLE001
            ok, err = False, str(exc)
        results.append(rec("F12_path_with_spaces", "install", ok, error=err))

        # F13 link creation failure after publish -> inert package
        c = fresh_comfy(root / "f13"); d = root / "d13"
        def boom(self, *a, **k):
            raise OSError("injected link failure")
        try:
            with mock.patch.object(Path, "symlink_to", boom):
                deployment.install(DELIVERY, d, c)
            ok = False; err = ""
        except OSError as exc:
            ok, err = True, str(exc)
        results.append(rec("F13_link_failure_inert_package", "package retained, no link",
                           ok and d.is_dir() and not os.path.lexists(c / "custom_nodes/qir21_dispatch"),
                           error=err))

        # F14 external QIR2.0 activation flag
        c = fresh_comfy(root / "f14")
        old = os.environ.get("QIR20_EXACT_GEMM")
        os.environ["QIR20_EXACT_GEMM"] = "on"
        try:
            deployment.install(DELIVERY, root / "d14", c); ok = False; err = ""
        except ValueError as exc:
            ok, err = True, str(exc)
        finally:
            if old is None:
                os.environ.pop("QIR20_EXACT_GEMM", None)
            else:
                os.environ["QIR20_EXACT_GEMM"] = old
        results.append(rec("F14_legacy_activation_flag", "refuse", ok, error=err))

        # F15 destination parent missing
        try:
            deployment.install(DELIVERY, root / "missing-parent/d", None); ok = False; err = ""
        except ValueError as exc:
            ok, err = True, str(exc)
        results.append(rec("F15_missing_parent", "refuse", ok, error=err))

        # F16 destination is symlink
        target = root / "real-dest"; target.mkdir()
        sl = root / "symlink-dest"; sl.symlink_to(target, target_is_directory=True)
        try:
            deployment.install(DELIVERY, sl, None); ok = False; err = ""
        except ValueError as exc:
            ok, err = True, str(exc)
        results.append(rec("F16_destination_symlink", "refuse", ok, error=err))

        # F17 package-only install (no comfy)
        deployment.install(DELIVERY, root / "d17", None)
        results.append(rec("F17_package_only_install", "installed no link",
                           (root / "d17" / "ARTIFACT_MANIFEST.json").is_file()))

        # F18 rollback with unowned/wrong link
        c = fresh_comfy(root / "f18"); d = root / "d18"
        deployment.install(DELIVERY, d, c)
        link = c / "custom_nodes/qir21_dispatch"
        link.unlink(); link.symlink_to(root / "other-target", target_is_directory=True)
        try:
            deployment.rollback(d, c); ok = False; err = ""
        except ValueError as exc:
            ok, err = True, str(exc)
        results.append(rec("F18_rollback_unowned_link", "refuse", ok, error=err,
                           link_preserved=os.path.lexists(link)))

        # F19 concurrent install (two processes, same destination)
        c = fresh_comfy(root / "f19"); d = root / "d19"
        env = dict(os.environ)
        cmd = [sys.executable, str(DELIVERY / "scripts/deployment.py"), "install", str(c)]
        env["QIR21_INSTALL_DIR"] = str(d)
        procs = [subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) for _ in range(2)]
        rcs = [p.wait(timeout=120) for p in procs]
        ok = all(rc == 0 for rc in rcs) and (c / "custom_nodes/qir21_dispatch").is_symlink()
        results.append(rec("F19_concurrent_install", "both serialize to success or safe refusal",
                           ok, returncodes=rcs))

    finally:
        pass
    verdict = "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"
    payload = {"experiment": "G02-deployment-fault-matrix", "verdict": verdict,
               "results": results, "temp_root": str(root)}
    (OUT / "G02_DEPLOYMENT_MATRIX.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({"verdict": verdict,
                      "cases": [{"case": r["case"], "status": r["status"]} for r in results]},
                     indent=1))


if __name__ == "__main__":
    main()
