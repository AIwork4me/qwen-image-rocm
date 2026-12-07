# ruff: noqa: E501
#!/usr/bin/env python3
"""Finalize QIR-1.1 evidence: soak, verdict, artifact manifest. Idempotent."""

from __future__ import annotations

import hashlib
import json
import statistics as st
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "bench/results/qir-kernel-1.1"
C = ROOT / "campaign/qir-kernel-1.1"
R = Path("/opt/work/qir11/results")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# soak
soak_src = R / "soak11b" / "SOAK_RECORDS.jsonl"
summary = {}
if soak_src.exists():
    recs = [json.loads(line) for line in soak_src.read_text().splitlines() if line.strip()]
    (B / "soak").mkdir(exist_ok=True)
    (B / "soak" / "SOAK_RECORDS.jsonl").write_text(soak_src.read_text())

    def sel(w):
        return [r for r in recs if r["w"] == w and r.get("status") == "PASS"]

    def med(xs):
        return round(st.median(xs), 4) if xs else None

    def p95(xs):
        if not xs:
            return None
        s = sorted(xs)
        return round(s[min(len(s) - 1, int(0.95 * len(s)))], 4)

    s1024 = sel(1024)
    s2048 = sel(2048)
    cached = [r["step_times_s"][-1] for r in s1024 if r.get("step_times_s")]
    dit = [r["dit_s"] for r in s1024 if r.get("dit_s")]
    vae = [r["vae_s"] for r in s1024 if r.get("vae_s")]
    vr = [r["vram_peak_mb"] for r in s1024]
    after = [r["vram_after_mb"] for r in s1024 if r.get("vram_after_mb")]
    summary = dict(
        planned_1024=100,
        completed_1024=len(s1024),
        planned_2048=20,
        completed_2048=len(s2048),
        failures=sum(1 for r in recs if r.get("status") != "PASS"),
        cached_step_1024_ms=dict(
            median=med(cached),
            p95=p95(cached),
            min=min(cached) if cached else None,
            max=max(cached) if cached else None,
        ),
        dit_1024_s=dict(
            median=med(dit),
            p95=p95(dit),
            min=min(dit) if dit else None,
            max=max(dit) if dit else None,
        ),
        vae_1024_s=dict(median=med(vae), p95=p95(vae)),
        vram_peak_1024_mb=max(vr) if vr else None,
        vram_used_after_first_mb=after[0] if after else None,
        vram_used_after_last_mb=after[-1] if after else None,
        vram_drift_mb=round(after[-1] - after[0], 1) if len(after) > 1 else None,
        dit_2048_s=dict(median=med([r["dit_s"] for r in s2048 if r.get("dit_s")])),
        vae_2048_s=dict(median=med([r["vae_s"] for r in s2048 if r.get("vae_s")])),
        vram_peak_2048_mb=max([r["vram_peak_mb"] for r in s2048]) if s2048 else None,
        note="real denominator; interrupted partial runs are not rounded up",
    )
    (C / "SOAK_SUMMARY.json").write_text(json.dumps(summary, indent=1))
    (B / "SOAK_SUMMARY.json").write_text(json.dumps(summary, indent=1))
    md = f"""# Stability Soak Report (QIR-KERNEL-1.1)

Candidate: QIR-SAFE Fused QKV + XOR GEMM (INT8), frozen conditioning. 2048² uses
tiled VAE 1024/overlap128. One server per resolution; varied prompts and seeds.

| Metric | Value |
|---|---|
| 1024² completed / planned | {len(s1024)} / 100 |
| 2048² completed / planned | {len(s2048)} / 20 |
| Failures | {summary["failures"]} |
| 1024² cached step median / P95 / min / max (ms) | {summary["cached_step_1024_ms"]} |
| 1024² DiT median / P95 (s) | {summary["dit_1024_s"]} |
| 1024² VAE median (s) | {summary["vae_1024_s"]} |
| 1024² device peak (MB) | {summary["vram_peak_1024_mb"]} |
| 1024² resident after first/last run (MB) | {summary["vram_used_after_first_mb"]} / {summary["vram_used_after_last_mb"]} |
| VRAM drift (MB) | {summary["vram_drift_mb"]} |
| 2048² DiT median (s) | {summary["dit_2048_s"]} |
| 2048² VAE median (s) | {summary["vae_2048_s"]} |
| 2048² device peak (MB) | {summary["vram_peak_2048_mb"]} |

Historical 1.0 30/5 soak is not reused. OOM/crash injection: NOT_RUN (not
fabricated). Recovery: fresh server per arm was exercised repeatedly; port
refusal prevents orphan attachment.
"""
    (ROOT / "docs/qir-kernel-1.1/STABILITY_SOAK_REPORT.md").write_text(md)
    print(
        "soak summary",
        json.dumps({k: summary[k] for k in ("completed_1024", "completed_2048", "failures")}),
    )

# artifact manifest
files = []
for base in [
    "kernels",
    "bench/qir_kernel_lab",
    "bench/results/qir-kernel-1.1",
    "campaign/qir-kernel-1.1",
    "docs/qir-kernel-1.1",
    "reports/qir-kernel-1.1",
    "integrations/comfyui/qir_gemm11",
    "tools",
    "tests/qir_kernel_lab",
]:
    for p in (ROOT / base).rglob("*"):
        if p.is_file() and p.suffix not in (".png", ".pyc") and "__pycache__" not in p.parts:
            files.append(
                {"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p)}
            )
manifest = {
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "root": "repo",
    "files": sorted(files, key=lambda x: x["path"]),
    "note": "Raw traces/profiles stayed on overlay and are indexed by SHA in PIXEL_HASHES/records; weights are not committed.",
}
(C / "ARTIFACT_MANIFEST.json").write_text(json.dumps(manifest, indent=1))
print("artifact files", len(files))

# verdict update
vp = ROOT / "reports/qir-kernel-1.1/FINAL_VERDICT.json"
v = json.loads(vp.read_text())
if summary:
    v["stability_status"] = (
        f"SOAK_{summary['completed_1024']}x1024_{summary['completed_2048']}x2048_{summary['failures']}_FAILURES"
    )
    v["soak_summary"] = {
        k: summary[k]
        for k in (
            "completed_1024",
            "completed_2048",
            "failures",
            "cached_step_1024_ms",
            "vram_peak_1024_mb",
            "vram_drift_mb",
        )
    }
for extra in ["mutation", "triton", "reduced_steps"]:
    p = B / f"{extra}.json"
    if p.exists():
        v.setdefault("evidence_extra", {})[extra] = json.loads(p.read_text())
vp.write_text(json.dumps(v, indent=1))
print("verdict updated")
