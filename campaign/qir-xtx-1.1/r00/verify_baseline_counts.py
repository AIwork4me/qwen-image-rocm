#!/usr/bin/env python
"""Recompute the structural claims used by the R00 legacy-baseline acceptance.

Work package R00 of MISSION QIR-XTX-1.1. Every count printed here is derived
from files in this repository, never from the narrative reports.

Checks:
  C1  18 GEMM records in X03 raw, all platform=windows_native, rocm=7.14.1
  C2  36-slot matrix: 18 Windows rows executed, 18 WSL2 rows not executed,
      0 rows with an admitted exact candidate
  C3  X03 scoreboard admission statuses (all NOT_ADMITTED_EXACT)
  C4  no X05 (Origami) artifact directory is tracked in git
  C5  hardware identity: runtime counter value and its basis
  C6  memory timeline: which fields exist; migration/paging evidence present?
  C7  VAE operator artifacts and the two retained speedup values
  C8  WSL2 blocker evidence (wsl --status exit code)
  C9  attention backends: which shapes produced results vs OOM
  C10 MiB -> GiB conversion of the X07 memory peaks
"""
from __future__ import annotations

import csv
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[3]
WN = REPO / "campaign" / "qir-xtx-1.0" / "windows_native"
REPORTS = REPO / "reports" / "qir-xtx-1.0"
LABEL = "WINDOWS_NATIVE_ROCM_7_14_1"


def rel(p: pathlib.Path) -> str:
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:
        return str(p)


def git(*args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(REPO)] + list(args), capture_output=True, text=True)
    return proc.stdout


def rows_of(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def check_c1(failures: list[str]) -> None:
    raw = WN / "X03" / "gemm_runs.jsonl"
    rows = rows_of(raw)
    plat = sorted({r["platform"] for r in rows})
    rocm = sorted({r["rocm"] for r in rows})
    torchs = sorted({r["torch"] for r in rows})
    print("C1 %s: %d records" % (rel(raw), len(rows)))
    print("   platforms=%s rocm=%s torch=%s" % (plat, rocm, torchs))
    if len(rows) != 18:
        failures.append("C1 record count %d != 18" % len(rows))
    if plat != ["windows_native"]:
        failures.append("C1 platform set %s" % plat)
    if rocm != ["7.14.1"]:
        failures.append("C1 rocm set %s" % rocm)


def check_c2(failures: list[str]) -> None:
    matrix = REPORTS / "GEMM_36_SLOT_QUALIFICATION_MATRIX.csv"
    with matrix.open(encoding="utf-8", newline="") as fh:
        slots = list(csv.DictReader(fh))
    win = [s for s in slots if s["platform"] == "windows_native_rocm7141"]
    wsl = [s for s in slots if s["platform"] == "wsl2_rocm102"]
    win_exec = [s for s in win if s["executed"].upper() == "TRUE"]
    wsl_exec = [s for s in wsl if s["executed"].upper() == "TRUE"]
    exact = [s for s in slots if s["exact_accelerated"].upper() == "TRUE"]
    fallback = [s for s in slots if s["stock_fallback"].upper() == "TRUE"]
    print("C2 %s: %d rows" % (rel(matrix), len(slots)))
    print("   windows rows=%d executed=%d | wsl2 rows=%d executed=%d | "
          "exact_accelerated=%d | stock_fallback=%d"
          % (len(win), len(win_exec), len(wsl), len(wsl_exec),
             len(exact), len(fallback)))
    got = (len(slots), len(win), len(wsl), len(win_exec), len(wsl_exec),
           len(exact), len(fallback))
    if got != (36, 18, 18, 18, 0, 0, 18):
        failures.append("C2 unexpected coverage tuple %s" % (got,))


def check_c3(failures: list[str]) -> None:
    board = WN / "X03" / "NATIVE_GEMM_EXACT_SCOREBOARD.csv"
    with board.open(encoding="utf-8", newline="") as fh:
        scored = list(csv.DictReader(fh))
    adm: dict[str, int] = {}
    for s in scored:
        adm[s["admission_status"]] = adm.get(s["admission_status"], 0) + 1
    eq = sum(1 for s in scored if s["raw_bytes_equal"].upper() == "TRUE")
    print("C3 %s: %d shapes, admission=%s, raw_bytes_equal=%d"
          % (rel(board), len(scored), adm, eq))
    if adm != {"NOT_ADMITTED_EXACT": 18} or eq != 0:
        failures.append("C3 unexpected admission/equality counts")


def check_c4(failures: list[str]) -> None:
    tracked = [p for p in git("ls-files", "campaign/qir-xtx-1.0").splitlines()
               if p.strip()]
    x05 = [p for p in tracked
           if "/X05/" in p or p.rstrip("/").endswith("/X05")]
    print("C4 tracked paths under campaign/qir-xtx-1.0: %d; X05 artifacts: %d"
          % (len(tracked), len(x05)))
    print("   tracked work-package dirs: %s"
          % sorted({p.split('/')[3] for p in tracked if p.count('/') >= 3}))
    if x05:
        failures.append("C4 X05 artifacts unexpectedly present")


def check_c5(failures: list[str]) -> None:
    path = WN / "X00" / "DUAL_TRACK_GPU_IDENTITY.json"
    ident = json.loads(path.read_text(encoding="utf-8"))
    hip = ident["hip"]
    compute_units = hip["compute_units"]
    total_bytes = hip["total_memory_bytes"]
    print("C5 %s: hip.compute_units=%s, gcnArchName=%s, "
          "total_memory_bytes=%d (%.2f GiB)"
          % (rel(path), compute_units, hip["gcnArchName"], total_bytes,
             total_bytes / 1024 ** 3))
    print("   note: field is the HIP runtime multiProcessorCount (WGP basis), "
          "not a physical CU count")
    if compute_units != 48:
        failures.append("C5 runtime counter changed")


def check_c6(failures: list[str]) -> list[dict]:
    timeline = WN / "X07" / "NATIVE_BF16_MEMORY_TIMELINE.jsonl"
    tl = rows_of(timeline)
    keys = sorted(set().union(*[set(r) for r in tl]))
    peak_fields = [k for k in keys if "peak" in k or "median" in k]
    mig_fields = [k for k in keys
                  if any(t in k.lower() for t in ("migrat", "page", "evict", "fault"))]
    print("C6 %s: %d records" % (rel(timeline), len(tl)))
    print("   peak/median fields: %s" % peak_fields)
    print("   migration/paging fields: %s" % mig_fields)
    if mig_fields:
        failures.append("C6 unexpected migration fields")
    for r in tl:
        print("   %-24s dedicated_peak=%9.1f MiB shared_peak=%8.1f MiB "
              "adapter_peak=%9.1f MiB"
              % (r["tag"], r["pid_dedicated_peak_mib"],
                 r["pid_shared_peak_mib"], r["adapter_dedicated_peak_mib"]))
    return tl


def check_c7(failures: list[str]) -> None:
    path = WN / "X06" / "VAE_CONV_OPERATOR_RESULT.json"
    vae = json.loads(path.read_text(encoding="utf-8"))
    j_speed = vae["speedup"]
    j_pair = vae["conv3d_ms"] / vae["conv2d_ms"]
    md = (WN / "X06" / "VAE_CONV3D_TO_CONV2D_REQUALIFICATION.md").read_text(encoding="utf-8")
    print("C7 %s: speedup field=%.6f, recomputed conv3d/conv2d=%.6f, value_equal=%s"
          % (rel(path), j_speed, j_pair, vae["gpu_cmp"]["raw_bytes_equal"]))
    print("   md table quotes 0.2285/0.1392 = %.6f "
          "(different pair; artifact conflict recorded)" % (0.2285 / 0.1392))
    print("   guard temporal_kernel=%s can_specialize=%s mutation_tk3_rejected=%s"
          % (vae["guard"]["temporal_kernel"], vae["guard"]["can_specialize"],
             vae["guard"]["mutation_tk3_rejected"]))
    if "1.64" not in md:
        failures.append("C7 md no longer quotes 1.64x")


def check_c8(failures: list[str]) -> None:
    path = REPO / "campaign" / "qir-xtx-1.0" / "wsl2" / "X00" / "WSL2_TRACK_BLOCKER.json"
    blocker = json.loads(path.read_text(encoding="utf-8"))
    print("C8 %s: wsl_status_exit_code=%s, lxss_registry_key_present=%s"
          % (rel(path), blocker["evidence"]["wsl_status_exit_code"],
             blocker["evidence"]["lxss_registry_key_present"]))
    if blocker["evidence"]["wsl_status_exit_code"] != 50:
        failures.append("C8 wsl exit code changed")


def check_c9(failures: list[str]) -> None:
    path = WN / "X04" / "ATTENTION_BACKEND_RESULT.json"
    attn = json.loads(path.read_text(encoding="utf-8"))
    ok = [a for a in attn if a.get("status") != "FAIL"]
    fail = [a for a in attn if a.get("status") == "FAIL"]
    print("C9 %s: %d records, %d measured, %d OOM"
          % (rel(path), len(attn), len(ok), len(fail)))
    for a in attn:
        if a.get("status") == "FAIL":
            detail = "FAIL/OOM"
        else:
            detail = "admission=%s speedup=%.4f" % (a["admission"], a["speedup"])
        print("   %-14s %s" % (a["experiment_id"], detail))


def check_c10(failures: list[str], tl: list[dict]) -> None:
    print("C10 MiB -> GiB conversion of the X07 peaks (1 GiB = 1024 MiB):")
    dedicated = [r["pid_dedicated_peak_mib"] for r in tl]
    shared = [r["pid_shared_peak_mib"] for r in tl]
    cold_tags = ("bf16_1024_s24_cold", "bf16_1024_s24_warm")
    load_resident = [r["pid_dedicated_peak_mib"] for r in tl if r["tag"] not in cold_tags]
    print("   dedicated peak, all 6 records: %.1f - %.1f MiB = %.4f - %.4f GiB"
          % (min(dedicated), max(dedicated),
             min(dedicated) / 1024, max(dedicated) / 1024))
    print("   dedicated peak, 4 load-resident records: %.1f - %.1f MiB = "
          "%.4f - %.4f GiB"
          % (min(load_resident), max(load_resident),
             min(load_resident) / 1024, max(load_resident) / 1024))
    print("   shared    peak range: %.1f - %.1f MiB = %.4f - %.4f GiB"
          % (min(shared), max(shared),
             min(shared) / 1024, max(shared) / 1024))
    last = tl[-1]
    print("   headline 2048_s40: dedicated %.1f MiB = %.4f GiB, "
          "shared %.1f MiB = %.4f GiB"
          % (last["pid_dedicated_peak_mib"], last["pid_dedicated_peak_mib"] / 1024,
             last["pid_shared_peak_mib"], last["pid_shared_peak_mib"] / 1024))
    print("   legacy narrative says 22.46 GiB dedicated and 4.37 GiB shared; "
          "22.46 GiB would require %.1f MiB and 4.37 GiB would require %.1f MiB "
          "- neither is present in the raw records." % (22.46 * 1024, 4.37 * 1024))
    print("   22 GiB target = %.0f MiB; dedicated peak exceeds it -> target missed"
          % (22 * 1024))
    if not (22 * 1024 < max(dedicated) < 22.46 * 1024):
        failures.append("C10 dedicated peak not in the expected 22 GiB..22.46 GiB window")


def main() -> int:
    failures: list[str] = []
    print("R00 structural verification (MISSION QIR-XTX-1.1)")
    print("repo root: %s" % REPO)
    print("environment label under acceptance: %s" % LABEL)
    print()

    check_c1(failures)
    check_c2(failures)
    check_c3(failures)
    check_c4(failures)
    check_c5(failures)
    tl = check_c6(failures)
    check_c7(failures)
    check_c8(failures)
    check_c9(failures)
    check_c10(failures, tl)

    print()
    if failures:
        print("FAILURES: %d" % len(failures))
        for f in failures:
            print("  - %s" % f)
        return 1
    print("ALL STRUCTURAL CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
