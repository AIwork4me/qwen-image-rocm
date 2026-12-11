# ruff: noqa: E501, E702
#!/usr/bin/env python3
"""G02 W03/W04: activation rejection and tainted-worker retirement."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT / "delivery/qir-kernel-2.1"
OUT = ROOT / "reports/qir-gpu-requal-1.0"
PY = "/opt/venv/bin/python3"
sys.path.insert(0, str(DELIVERY / "scripts"))
import deployment  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_variant(base: Path, name: str, mutate) -> Path:
    p = base / name
    shutil.copytree(DELIVERY, p)
    mutate(p)
    subprocess.run([PY, str(p / "scripts/build_manifest.py")], check=True,
                   capture_output=True)
    return p


def install_variant(pkg: Path, comfy: Path, dest: Path):
    if os.path.lexists(comfy / "custom_nodes/qir21_dispatch"):
        (comfy / "custom_nodes/qir21_dispatch").unlink()
    if dest.exists():
        shutil.rmtree(dest)
    deployment.install(pkg, dest, comfy)


def run_worker(dest: Path, comfy: Path, port: int, mode="gemm", timeout=90):
    env = dict(os.environ)
    for k in ("PYTORCH_TUNABLEOP_ENABLED", "PYTORCH_TUNABLEOP_TUNING"):
        env.pop(k, None)
    env.update({"QIR21_INSTALL_DIR": str(dest), "QIR21_COMFYUI_DIR": str(comfy)})
    cmd = [PY, str(dest / "scripts/worker.py"), str(comfy), "--mode", mode,
           "--port", str(port), "--startup-timeout", "60"]
    p = subprocess.Popen(cmd, cwd=str(dest), env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    try:
        out, _ = p.communicate(timeout=timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        p.kill(); out, _ = p.communicate(); rc = "TIMEOUT"
    return {"rc": rc, "tail": out[-2500:],
            "retired": "WORKER_RETIRED" in out,
            "accepted": "ACTIVATION_ACCEPTED" in out}


def main():
    print("START", flush=True)
    base = Path(tempfile.mkdtemp(prefix="qir21-act-", dir="/opt/work"))
    comfy = base / "ComfyUI"
    shutil.copytree("/opt/work/ComfyUI_g02", comfy, symlinks=True)
    for p in (comfy / "custom_nodes").iterdir():
        if p.name.startswith("qir21_dispatch"):
            p.unlink()
    results = []

    def wrong_hash(p):
        csv = p / "configs/gemm_exact_w7900_linux.csv"
        csv.write_text(csv.read_text().replace(",1.875", ",1.876"))

    def missing_csv(p):
        (p / "configs/gemm_exact_w7900_linux.csv").unlink()

    def bad_profile(p):
        prof = json.loads((p / "configs/w7900_linux_qir21.json").read_text())
        prof["match"]["gfx"] = "gfx9999"
        (p / "configs/w7900_linux_qir21.json").write_text(json.dumps(prof, indent=1))

    def tainted(p):
        csv = p / "configs/gemm_exact_w7900_linux.csv"
        lines = []
        for ln in csv.read_text().splitlines():
            if ln.startswith("GemmTunableOp_BFloat16_TN,tn_4096_4096_4096"):
                parts = ln.split(",")
                parts[2] = "Gemm_Rocblas_-1140856056"
                ln = ",".join(parts)
            lines.append(ln)
        csv.write_text("\n".join(lines) + "\n")
        prof = json.loads((p / "configs/w7900_linux_qir21.json").read_text())
        prof["csv_sha256"] = sha(csv)
        (p / "configs/w7900_linux_qir21.json").write_text(json.dumps(prof, indent=1))

    cases = [
        ("W03_wrong_csv_hash", wrong_hash, 8240),
        ("W03_missing_csv", missing_csv, 8241),
        ("W03_unsupported_profile", bad_profile, 8242),
        ("W04_tainted_after_selftest", tainted, 8243),
    ]
    for i, (name, mut, port) in enumerate(cases):
        print("CASE", name, flush=True)
        pkg = make_variant(base, f"pkg{i}", mut)
        dest = base / f"install{i}"
        install_variant(pkg, comfy, dest)
        print("running", name, flush=True)
        res = run_worker(dest, comfy, port)
        print("done", name, res["rc"], flush=True)
        expected = {
            "W03_wrong_csv_hash": (res["rc"] not in (0, "TIMEOUT") and not res["accepted"]),
            "W03_missing_csv": (res["rc"] not in (0, "TIMEOUT") and not res["accepted"]),
            "W03_unsupported_profile": (res["rc"] not in (0, "TIMEOUT") and not res["accepted"]),
            "W04_tainted_after_selftest": (res["rc"] not in (0, "TIMEOUT")
                                           and not res["accepted"] and res["retired"]),
        }[name]
        results.append({"case": name, "expected": "reject before serving",
                        "status": "PASS" if expected else "FAIL",
                        "worker": res})
        # child must not remain
        import requests
        try:
            requests.get(f"http://127.0.0.1:{port}/system_stats", timeout=1)
            alive = True
        except Exception:
            alive = False
        results[-1]["http_alive_after_exit"] = alive
        if alive:
            results[-1]["status"] = "FAIL"
    verdict = "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"
    payload = {"experiment": "G02-activation-fault-matrix", "verdict": verdict,
               "results": results, "temp_root": str(base)}
    (OUT / "G02_ACTIVATION_MATRIX.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({"verdict": verdict, "cases": [
        {"case": r["case"], "status": r["status"], "rc": r["worker"]["rc"],
         "retired": r["worker"]["retired"], "http_alive": r["http_alive_after_exit"]}
        for r in results]}, indent=1))


if __name__ == "__main__":
    main()
