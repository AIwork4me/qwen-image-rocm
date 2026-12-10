#!/usr/bin/env python
"""Recompute the structural claims used by the R00 legacy-baseline acceptance.

Work package R00 of MISSION QIR-XTX-1.1.  Every count printed here is derived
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


def rel(p: pathlib.Path) -> str:
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:
        return str(p)


def git(*args: str) -> str:
    proc = subprocess.run(["git", "-C", str(REPO)] + list(args), capture_output=True, text=True)
    return proc.stdout


def main() -> int:
    failures: list[str] = []
    print("R00 structural verification (MISSION QIR-XTX-1.1)")
    print("repo root: %s" % REPO)
    print("environment label under acceptance: WINDOWS_NATIVE_ROCM_7_14_1")
    print()

    # ---- C1 raw GEMM records -------------------------------------------------
    raw = WN / "X03" / "gemm_runs.jsonl"
    rows = [json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines() if l.strip()]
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

    # ---- C2 36-slot matrix ---------------------------------------------------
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
    print("   windows rows=%d executed=%d | wsl2 rows=%d executed=%d | exact_accelerated=%d | stock_fallback=%d"
          % (len(win), len(win_exec), len(wsl), len(wsl_exec), len(exact), len(fallback)))
    if (len(slots), len(win), len(wsl), len(win_exec), len(wsl_exec), len(exact), len(fallback)) != (36, 18, 18, 18, 0, 0, 18):
        failures.append("C2 unexpected coverage tuple")

    # ---- C3 scoreboard admission --------------------------------------------
    board = WN / "X03" / "NATIVE_GEMM_EXACT_SCOREBOARD.csv"
    with board.open(encoding="utf-8", newline="") as fh:
        scored = list(csv.DictReader(fh))
    adm = {}
    for s in scored:
        adm[s["admission_status"]] = adm.get(s["admission_status"], 0) + 1
    eq = sum(1 for s in scored if s["raw_bytes_equal"].upper() == "TRUE")
    print("C3 %s: %d shapes, admission=%s, raw_bytes_equal=%d"
          % (rel(board), len(scored), adm, eq))
    if adm != {"NOT_ADMITTED_EXACT": 18} or eq != 0:
        failures.append("C3 unexpected admission/equality counts")

    # ---- C4 Origami / X05 ----------------------------------------------------
    tracked = [p for p in git("ls-files", "campaign/qir-xtx-1.0").splitlines() if p.strip()]
    x05 = [p for p in tracked if "/X05/" in p or p.rstrip("/").endswith("/X05")]
    print("C4 tracked paths under campaign/qir-xtx-1.0: %d; X05 artifacts: %d" % (len(tracked), len(x05)))
    print("   tracked work-package dirs: %s" % sorted({p.split('/')[3] for p in tracked if p.count('/') >= 3}))
    if x05:
        failures.append("C4 X05 artifacts unexpectedly present")

    # ---- C5 hardware identity ------------------------------------------------
    ident = json.loads((WN / "X00" / "DUAL_TRACK_GPU_IDENTITY.json").read_text(encoding="utf-8"))
    hip = ident["hip"]
    compute_units = hip["compute_units"]
    total_bytes = hip["total_memory_bytes"]
    print("C5 %s: hip.compute_units=%s, gcnArchName=%s, total_memory_bytes=%d (%.2f GiB)"
          % (rel(WN / "X00" / "DUAL_TRACK_GPU_IDENTITY.json"), compute_units, hip["gcnArchName"],
             total_bytes, total_bytes / 1024 ** 3))
    print("   note: field is the HIP runtime multiProcessorCount (WGP basis), not a physical CU count")
    if compute_units != 48:
        failures.append("C5 runtime counter changed")

    # ---- C6 memory timeline fields ------------------------------------------
    timeline = WN / "X07" / "NATIVE_BF16_MEMORY_TIMELINE.jsonl"
    tl = [json.loads(l) for l in timeline.read_text(encoding="utf-8").splitlines() if l.strip()]
    keys = sorted(set().union(*[set(r) for r in tl]))
    peak_fields = [k for k in keys if "peak" in k or "median" in k]
    mig_fields = [k for k in keys if any(t in k.lower() for t in ("migrat", "page", "evict", "fault"))]
    print("C6 %s: %d records" % (rel(timeline), len(tl)))
    print("   peak/median fields: %s" % peak_fields)
    print("   migration/paging fields: %s" % mig_fields)
    if mig_fields:
        failures.append("C6 unexpected migration fields")
    for r in tl:
        print("   %-24s dedicated_peak=%9.1f MiB shared_peak=%8.1f MiB adapter_peak=%9.1f MiB"
              % (r["tag"], r["pid_dedicated_peak_mib"], r["pid_shared_peak_mib"], r["adapter_dedicated_peak_mib"]))

    # ---- C7 VAE artifacts ----------------------------------------------------
    vae_json = json.loads((WN / "X06" / "VAE_CONV_OPERATOR_RESULT.json").read_text(encoding="utf-8"))
    j_speed = vae_json["speedup"]
    j_pair = vae_json["conv3d_ms"] / vae_json["conv2d_ms"]
    md_text = (WN / "X06" / "VAE_CONV3D_TO_CONV2D_REQUALIFICATION.md").read_text(encoding="utf-8")
    print("C7 %s: speedup field=%.6f, recomputed conv3d/conv2d=%.6f, value_equal=%s"
          % (rel(WN / "X06" / "VAE_CONV_OPERATOR_RESULT.json"), j_speed, j_pair, vae_json["gpu_cmp"]["raw_bytes_equal"]))
    print("   md table quotes 0.2285/0.1392 = %.6f (different pair; artifact conflict recorded)" % (0.2285 / 0.1392))
    print("   guard temporal_kernel=%s can_specialize=%s mutation_tk3_rejected=%s"
          % (vae_json["guard"]["temporal_kernel"], vae_json["guard"]["can_specialize"],
             vae_json["guard"]["mutation_tk3_rejected"]))
    if "1.64" not in md_text:
        failures.append("C7 md no longer quotes 1.64x")

    # ---- C8 WSL2 blocker -----------------------------------------------------
    blocker = json.loads((REPO / "campaign" / "qir-xtx-1.0" / "wsl2" / "X00" / "WSL2_TRACK_BLOCKER.json").read_text(encoding="utf-8"))
    print("C8 %s: wsl_status_exit_code=%s, lxss_registry_key_present=%s"
          % (rel(REPO / "campaign" / "qir-xtx-1.0" / "wsl2" / "X00" / "WSL2_TRACK_BLOCKER.json"),
             blocker["evidence"]["wsl_status_exit_code"], blocker["evidence"]["lxss_registry_key_present"]))
    if blocker["evidence"]["wsl_status_exit_code"] != 50:
        failures.append("C8 wsl exit code changed")

    # ---- C9 attention --------------------------------------------------------
    attn = json.loads((WN / "X04" / "ATTENTION_BACKEND_RESULT.json").read_text(encoding="utf-8"))
    ok = [a for a in attn if a.get("status") != "FAIL"]
    fail = [a for a in attn if a.get("status") == "FAIL"]
    print("C9 %s: %d records, %d measured, %d OOM" % (rel(WN / "X04" / "ATTENTION_BACKEND_RESULT.json"), len(attn), len(ok), len(fail)))
    for a in attn:
        print("   %-14s %s" % (a["experiment_id"], "FAIL/OOM" if a.get("status") == "FAIL" else "admission=%s speedup=%.4f" % (a["admission"], a["speedup"])))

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
