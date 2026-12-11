# ruff: noqa: E501, E702
#!/usr/bin/env python3
"""G02 worker launcher lifecycle matrix (owned processes only)."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INSTALL = Path("/opt/work/qir-install-g02b")
COMFY = Path("/opt/work/ComfyUI_g02")
PY = "/opt/venv/bin/python3"
OUT = ROOT / "reports/qir-gpu-requal-1.0"
OUT.mkdir(parents=True, exist_ok=True)


def base_env(extra=None):
    env = dict(os.environ)
    for k in ("PYTORCH_TUNABLEOP_ENABLED", "PYTORCH_TUNABLEOP_TUNING",
              "PYTORCH_TUNABLEOP_FILENAME", "QIR21_EXACT_GEMM", "QIR21_VAE_CONV2D"):
        env.pop(k, None)
    env.update({"QIR21_INSTALL_DIR": str(INSTALL), "QIR21_COMFYUI_DIR": str(COMFY)})
    if extra:
        env.update(extra)
    return env


def start(mode="stock", port=8220, extra_env=None, timeout="120"):
    cmd = [PY, str(INSTALL / "scripts/worker.py"), str(COMFY), "--mode", mode,
           "--port", str(port), "--startup-timeout", timeout]
    return subprocess.Popen(cmd, cwd=str(INSTALL), env=base_env(extra_env),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def wait_receipt(p, timeout=60):
    t0 = time.time()
    lines = []
    while time.time() - t0 < timeout:
        line = p.stdout.readline()
        if not line:
            break
        lines.append(line)
        if line.startswith("QIR21 ACTIVATION_ACCEPTED "):
            return json.loads(line.split(" ", 2)[2]), lines
    return None, lines


def alive(pid):
    return Path(f"/proc/{pid}").exists()


def stop(p, sig=signal.SIGINT):
    if p.poll() is None:
        p.send_signal(sig)
    try:
        rc = p.wait(timeout=25)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = p.wait(timeout=10)
        return rc, True
    return rc, False


def run_signal(name, sig):
    p = start(port=8220)
    receipt, lines = wait_receipt(p)
    if not receipt:
        return {"case": name, "status": "FAIL", "reason": "no_receipt",
                "tail": "".join(lines[-10:])}
    rc, killed = stop(p, sig)
    time.sleep(1)
    return {"case": name, "status": "PASS" if (not alive(receipt["pid"]) and rc != 0)
            else "FAIL", "launcher_rc": rc, "child_pid": receipt["pid"],
            "child_gone": not alive(receipt["pid"]), "needed_sigkill": killed}


def run_timeout():
    p = start(port=8221, timeout="0.1")
    try:
        rc = p.wait(timeout=40)
    except subprocess.TimeoutExpired:
        p.kill(); rc = p.wait(); killed = True
    else:
        killed = False
    tail = "".join(p.stdout.readlines()[-10:]) if p.stdout else ""
    return {"case": "startup_timeout", "status": "PASS" if rc != 0 else "FAIL",
            "launcher_rc": rc, "needed_sigkill": killed, "tail": tail[-800:]}


def run_port_conflict():
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 8222)); s.listen(1)
    p = start(port=8222)
    try:
        rc = p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill(); rc = p.wait()
    finally:
        s.close()
    tail = "".join(p.stdout.readlines()[-20:]) if p.stdout else ""
    return {"case": "port_conflict", "status": "PASS" if rc != 0 else "FAIL",
            "launcher_rc": rc, "tail": tail[-1200:]}


def run_cache_conflict():
    cache = COMFY / "tunableop_results0.csv"
    cache.write_text("GemmTunableOp_BFloat16_TN,tn_1_1_1_ld_1_1_1,Gemm_Rocblas_1,0.1\n")
    try:
        p = start(mode="gemm", port=8223)
        receipt, lines = wait_receipt(p, timeout=90)
        rc = p.poll()
        if rc is None:
            rc, _ = stop(p)
        return {"case": "existing_cache_conflict", "status": "PASS" if receipt is None and rc != 0 else "FAIL",
                "launcher_rc": rc, "receipt": receipt,
                "tail": "".join(lines[-20:])[-1200:]}
    finally:
        cache.unlink(missing_ok=True)


def run_external_env():
    p = start(port=8224, extra_env={"PYTORCH_TUNABLEOP_ENABLED": "1"})
    try:
        rc = p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill(); rc = p.wait()
    tail = "".join(p.stdout.readlines()[-10:]) if p.stdout else ""
    return {"case": "external_tunableop_env", "status": "PASS" if rc != 0 else "FAIL",
            "launcher_rc": rc, "tail": tail[-800:]}


def run_repeated_start():
    p1 = start(port=8225)
    r1, l1 = wait_receipt(p1)
    if not r1:
        return {"case": "repeated_start", "status": "FAIL", "reason": "first_no_receipt"}
    p2 = start(port=8225)
    try:
        rc2 = p2.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p2.kill(); rc2 = p2.wait()
    rc1, _ = stop(p1)
    time.sleep(1)
    return {"case": "repeated_start", "status": "PASS" if rc2 != 0 and not alive(r1["pid"]) else "FAIL",
            "second_rc": rc2, "first_child_gone": not alive(r1["pid"]),
            "tail": "".join(p2.stdout.readlines()[-10:])[-800:]}


def main():
    results = []
    results.append(run_signal("sigint_launcher", signal.SIGINT))
    results.append(run_signal("sigterm_launcher", signal.SIGTERM))
    results.append(run_timeout())
    results.append(run_port_conflict())
    results.append(run_cache_conflict())
    results.append(run_external_env())
    results.append(run_repeated_start())
    verdict = "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"
    out = {"experiment": "G02-worker-lifecycle", "install": str(INSTALL),
           "verdict": verdict, "results": results}
    (OUT / "G02_LIFECYCLE_MATRIX.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"verdict": verdict, "cases": [
        {"case": r["case"], "status": r["status"], "rc": r.get("launcher_rc", r.get("second_rc"))}
        for r in results]}, indent=1))


if __name__ == "__main__":
    main()
