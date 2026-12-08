"""Q21 TunableOp fault-injection matrix (T01..T20).

Real GPU behaviour is collected in fresh processes; mocked failures are marked
``mock`` in the output.  The orchestrator never treats a mock as physical ROCm
evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "delivery" / "qir-kernel-2.1"
CONFIGS = PKG / "configs"
PY = os.environ.get("QIR21_PYTHON", sys.executable)


def _import_pkg():
    sys.path.insert(0, str(PKG))
    from src import gemm_dispatch  # noqa: E402

    return gemm_dispatch


def _hash(t):
    import torch

    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def _tensor(shape, seed):
    import torch

    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(shape, device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)


def _copy_configs(dst: Path) -> Path:
    shutil.copytree(CONFIGS, dst)
    return dst


def _fresh_workdir(workdir: Path) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    for p in workdir.glob("tunableop_results*.csv"):
        p.unlink()


def scenario(sid: str, workdir: Path) -> dict:
    gd = _import_pkg()
    import torch

    _fresh_workdir(workdir)
    os.chdir(workdir)
    out = {"id": sid}

    if sid == "T01":
        st = gd.enable_exact_gemm(mode="on")
        out.update(
            physical=True,
            expect="ACTIVE",
            got=st.state,
            enabled=st.enabled,
            code=st.reason_code,
            selftest=st.selftest,
        )
    elif sid in ("T02", "T03", "T04", "T05", "T06", "T11"):
        cfg = _copy_configs(workdir / "cfg")
        csv = cfg / "gemm_exact_w7900_linux.csv"
        if sid == "T02":
            csv.unlink()
        elif sid == "T03":
            csv.write_text("")
        elif sid == "T04":
            csv.write_bytes(os.urandom(512))
        elif sid == "T05":
            csv.write_bytes(csv.read_bytes()[:200])
        elif sid == "T06":
            csv.write_text(csv.read_text().replace("5.2.0.dabb6df2b9", "0.0.0-bogus", 1))
        elif sid == "T11":
            lines = csv.read_text().splitlines()
            lines.append(lines[5])
            csv.write_text("\n".join(lines) + "\n")
        st = gd.enable_exact_gemm(mode="on", config_dir=cfg)
        out.update(
            physical=True, expect="REJECT", got=st.state, enabled=st.enabled, code=st.reason_code
        )
    elif sid == "T07":
        cfg = _copy_configs(workdir / "cfg")
        prof = json.loads((cfg / "w7900_linux_qir21.json").read_text())
        prof["match"]["gfx"] = "gfx1101"
        (cfg / "w7900_linux_qir21.json").write_text(json.dumps(prof))
        st = gd.enable_exact_gemm(mode="on", config_dir=cfg)
        out.update(
            physical=False,
            mock="profile gfx changed; live GPU is gfx1100",
            expect="REJECT",
            got=st.state,
            enabled=st.enabled,
            code=st.reason_code,
        )
    elif sid == "T08":
        cfg = _copy_configs(workdir / "cfg")
        st = gd.enable_exact_gemm(
            mode="on", profile_name="rx7900xtx_linux_pending.json", config_dir=cfg
        )
        out.update(
            physical=True, expect="REJECT", got=st.state, enabled=st.enabled, code=st.reason_code
        )
    elif sid == "T09":
        x, w = _tensor((12345, 37), 1), _tensor((37, 37), 2)
        ref = torch.mm(x, w.t())
        refh = _hash(ref)
        st = gd.enable_exact_gemm(mode="on")
        got = torch.mm(x, w.t())
        out.update(
            physical=True,
            expect="UNKNOWN_SHAPE_STOCK",
            got=st.state,
            enabled=st.enabled,
            bitwise=bool(torch.equal(got, ref)),
            ref_hash=refh,
            got_hash=_hash(got),
        )
    elif sid == "T10":
        x, w = _tensor((4096, 4096), 3), _tensor((4096, 4096), 4)
        ref = torch.mm(x.to(torch.float16), w.t().to(torch.float16))
        st = gd.enable_exact_gemm(mode="on")
        got = torch.mm(x.to(torch.float16), w.t().to(torch.float16))
        out.update(
            physical=True,
            expect="FP16_DEFAULT_BITWISE",
            got=st.state,
            enabled=st.enabled,
            bitwise=bool(torch.equal(got, ref)),
        )
    elif sid == "T12":
        cache = workdir / "tunableop_results0.csv"
        header = "\n".join(
            [
                "Validator,PT_VERSION,2.10.0",
                "Validator,HIP_VERSION,702",
                "Validator,HIPBLASLT_VERSION,100202-dabb6df2b9",
                "Validator,GCN_ARCH_NAME,gfx1100",
                "Validator,ROCBLAS_VERSION,5.2.0.dabb6df2b9",
            ]
        )
        cache.write_text(
            header + "\nGemmTunableOp_BFloat16_TN,tn_4096_4096_4096_ld_4096_4096_4096,"
            "Gemm_Rocblas_-1140856079,1.75\n"
        )
        st = gd.enable_exact_gemm(mode="on")
        out.update(
            physical=True,
            expect="REJECT_CONFLICT",
            got=st.state,
            enabled=st.enabled,
            code=st.reason_code,
            cache_file=str(cache),
        )
    elif sid == "T13":
        import torch.cuda.tunable as tunable

        tunable.enable(True)
        st = gd.enable_exact_gemm(mode="on")
        out.update(
            physical=True,
            expect="REJECT_EXISTING_ENABLE",
            got=st.state,
            enabled=st.enabled,
            code=st.reason_code,
            tunable_enabled_before=True,
        )
        tunable.enable(False)
    elif sid == "T14":
        import torch.cuda.tunable as tunable

        tunable.tuning_enable(True)
        st = gd.enable_exact_gemm(mode="on")
        out.update(
            physical=True,
            expect="ACTIVE_TUNING_OFF",
            got=st.state,
            enabled=st.enabled,
            code=st.reason_code,
            tuning_after=bool(tunable.tuning_is_enabled()),
        )
    elif sid == "T15":
        import torch.cuda.tunable as tunable

        orig = tunable.read_file
        tunable.read_file = lambda *a, **k: False
        try:
            st = gd.enable_exact_gemm(mode="on")
        finally:
            tunable.read_file = orig
        out.update(
            physical=False,
            mock="tunable.read_file forced to return False",
            expect="TAINTED_ROLLBACK",
            got=st.state,
            enabled=st.enabled,
            code=st.reason_code,
            tainted=st.process_tainted,
            tunable_enabled_after=bool(tunable.is_enabled()),
        )
    elif sid == "T16":
        st1 = gd.enable_exact_gemm(mode="on")
        import torch.cuda.tunable as tunable

        n1 = len(tunable.get_results())
        st2 = gd.enable_exact_gemm(mode="on")
        n2 = len(tunable.get_results())
        out.update(
            physical=True,
            expect="IDEMPOTENT",
            first=st1.state,
            second=st2.state,
            second_code=st2.reason_code,
            entries_before=n1,
            entries_after=n2,
        )
    elif sid == "T17":
        errors = []
        results = []

        def worker():
            try:
                results.append(gd.enable_exact_gemm(mode="on"))
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        x, w = _tensor((4096, 4096), 5), _tensor((4096, 4096), 6)
        y = torch.mm(x, w.t())
        hashes = []
        lock = threading.Lock()

        def gemm_worker():
            z = torch.mm(x, w.t())
            with lock:
                hashes.append(_hash(z))

        gthreads = [threading.Thread(target=gemm_worker) for _ in range(4)]
        for t in gthreads:
            t.start()
        for t in gthreads:
            t.join()
        out.update(
            physical=True,
            expect="CONCURRENT_SAFE",
            errors=errors,
            states=[s.state for s in results],
            codes=[s.reason_code for s in results],
            unique_hashes=len(set(hashes)),
            reference_hash=_hash(y),
        )
    elif sid == "T18":
        import torch.cuda.tunable as tunable

        st = gd.enable_exact_gemm(mode="on")
        tunable.enable(False)
        guard_after_external_disable = gd.dispatch_guard()
        tunable.enable(True)
        out.update(
            physical=True,
            expect="EXTERNAL_STATE_VISIBLE",
            got=st.state,
            external_disable_detected=not guard_after_external_disable.ok,
            guard_code=guard_after_external_disable.code,
            limitation="another component can re-enable/disable the process singleton",
        )
    elif sid == "T19":
        x, w = _tensor((4096, 4096), 7), _tensor((4096, 4096), 8)
        ref = _hash(torch.mm(x, w.t()))
        st = gd.enable_exact_gemm(mode="on")
        activated_state, activated_enabled = st.state, st.enabled
        active_hash = _hash(torch.mm(x, w.t()))
        rb = gd.rollback("T19")
        rollback_state = rb.state
        stock_hash = _hash(torch.mm(x, w.t()))
        st2 = gd.enable_exact_gemm(mode="on")
        out.update(
            physical=True,
            expect="ROLLBACK_STOCK",
            activated=activated_state,
            activated_enabled=activated_enabled,
            active_bitwise=active_hash == ref,
            rollback_state=rollback_state,
            stock_bitwise=stock_hash == ref,
            reenable_blocked=st2.reason_code,
            reenable_enabled=st2.enabled,
        )
    elif sid == "T20A":
        cache_before = sorted(p.name for p in workdir.glob("tunableop_results*.csv"))
        st = gd.enable_exact_gemm(mode="on")
        x, w = _tensor((4096, 4096), 9), _tensor((4096, 4096), 10)
        h = _hash(torch.mm(x, w.t()))
        out.update(physical=True, activated=st.state, cache_before=cache_before, hash=h)
    elif sid == "T20B":
        cache_after = sorted(p.name for p in workdir.glob("tunableop_results*.csv"))
        import torch.cuda.tunable as tunable

        x, w = _tensor((4096, 4096), 9), _tensor((4096, 4096), 10)
        out.update(
            physical=True,
            tunable_enabled=bool(tunable.is_enabled()),
            results=len(tunable.get_results()),
            hash=_hash(torch.mm(x, w.t())),
            cache_after=cache_after,
        )
    else:
        raise SystemExit(f"unknown scenario {sid}")
    return out


def _run_child(sid: str, workdir: Path) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    cp = subprocess.run(
        [PY, __file__, "--scenario", sid, "--workdir", str(workdir)],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(workdir),
    )
    if cp.returncode != 0:
        return {"id": sid, "error": cp.stderr[-2000:]}
    lines = [line for line in cp.stdout.splitlines() if line.startswith("{")]
    return json.loads(lines[-1]) if lines else {"id": sid, "error": "no json"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario")
    ap.add_argument("--workdir", default="/work/qir21/fault")
    ap.add_argument("--out")
    args = ap.parse_args()
    workdir = Path(args.workdir)
    if args.scenario:
        print(json.dumps(scenario(args.scenario, workdir), sort_keys=True))
        return 0
    root = Path(args.out or (REPO / "bench" / "results" / "qir-kernel-2.1" / "q21_faults"))
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for sid in [f"T{i:02d}" for i in range(1, 20)]:
        log(f"running {sid}")
        results.append(_run_child(sid, workdir / sid))
    log("running T20A/T20B (worker restart)")
    t20a = _run_child("T20A", workdir / "T20")
    t20b = _run_child("T20B", workdir / "T20")
    t20 = {
        "id": "T20",
        "physical": True,
        "expect": "FRESH_WORKER_STOCK_NO_IMPLICIT_CACHE",
        "activation": t20a,
        "fresh_worker": t20b,
        "bitwise_vs_T20B": t20a.get("hash") == t20b.get("hash") if "hash" in t20a else None,
        "no_cache_written": t20a.get("cache_before") == [] and t20b.get("cache_after") == [],
    }
    results.append(t20)
    (root / "TUNABLEOP_FAULT_INJECTION_RESULTS.json").write_text(
        json.dumps({"mission": "QIR-KERNEL-2.1", "scenarios": results}, indent=1)
    )
    print("FAULTS_DONE", root)
    return 0


def log(msg: str) -> None:
    print(f"[faults] {msg}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
