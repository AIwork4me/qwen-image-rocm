"""Loaders for QIR-KERNEL-2.1 raw data used by the closure scripts."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COMPOSE = Path("/work/qir21/compose")
RESULTS = REPO / "bench" / "results" / "qir-kernel-2.1"


def load_json(path: str | Path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return default


def load_csv(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def _records(tagdir: Path) -> list[dict]:
    p = tagdir / "records.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line]


def _arm(rows, arm):
    return [r for r in rows if r.get("phase") == "timed" and r.get("arm", "").split("_r")[0] == arm]


def _median(xs):
    return round(statistics.median(xs), 4) if xs else None


def composition_matrix() -> list[dict]:
    return load_csv(RESULTS / "q24_composition" / "COMPOSITION_EXPERIMENT_MATRIX.csv")


def composition_numerical() -> list[dict]:
    return load_json(RESULTS / "q24_composition" / "COMPOSITION_NUMERICAL_RESULTS.json", [])


def high40() -> list[dict]:
    rows = []
    for tagdir in sorted(COMPOSE.glob("H*")):
        if not tagdir.is_dir():
            continue
        recs = _records(tagdir)
        if not recs:
            continue
        meta = load_json(tagdir / "meta.json", {})
        args = meta.get("args", {})
        timed = [r for r in recs if r.get("phase") == "timed"]
        A = _arm(recs, "baseline")
        D = _arm(recs, "combined")
        base = next((r for r in A if r.get("round") == 0), None)
        comb = next((r for r in D if r.get("round") == 0), None)
        peak = max(
            (r["vram_sampled_peak_bytes"] for r in timed if r.get("vram_sampled_peak_bytes")),
            default=None,
        )
        rows.append(
            {
                "tag": tagdir.name,
                "resolution": f"{args.get('width')}x{args.get('height')}",
                "steps": args.get("steps"),
                "A_wall_s": _median([r["wall_s"] for r in A]),
                "D_wall_s": _median([r["wall_s"] for r in D]),
                "A_dit_s": _median([r.get("ksampler_s") for r in A if r.get("ksampler_s")]),
                "D_dit_s": _median([r.get("ksampler_s") for r in D if r.get("ksampler_s")]),
                "A_vae_s": _median([r.get("vae_decode_s") for r in A if r.get("vae_decode_s")]),
                "D_vae_s": _median([r.get("vae_decode_s") for r in D if r.get("vae_decode_s")]),
                "peak_mb": round(peak / 2**20, 1) if peak else None,
                "pixel_exact": bool(
                    base and comb and base.get("pixel_sha256") == comb.get("pixel_sha256")
                ),
                "latent_exact": _latent_equal(tagdir, 0),
                "A_samples": len(A),
                "D_samples": len(D),
            }
        )
    for r in rows:
        if r["A_wall_s"] and r["D_wall_s"]:
            r["reduction_pct"] = round(100 * (r["A_wall_s"] - r["D_wall_s"]) / r["A_wall_s"], 3)
        else:
            r["reduction_pct"] = None
    return rows


def _latent_equal(tagdir: Path, rnd: int) -> bool | None:
    a = tagdir / "baseline" / f"latent_baseline_r{rnd}.pt"
    d = tagdir / "combined" / f"latent_combined_r{rnd}.pt"
    if not (a.exists() and d.exists()):
        return None
    import torch

    def h(p):
        t = torch.load(p, map_location="cpu", weights_only=False)["samples"]
        return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    return h(a) == h(d)


def vae_results() -> list[dict]:
    out = []
    for d in sorted(Path("/work/qir21").glob("vae*")):
        p = d / "VAE_FLOAT_OUTPUT_COMPARISON.json"
        if p.exists():
            v = load_json(p, {})
            v["dir"] = str(d)
            out.append(v)
    return out


def operator() -> dict:
    return load_json("/work/qir21/operator/operator_verify.json", {})


def trajectory() -> dict:
    return load_json(RESULTS / "q26_trajectory" / "TRAJECTORY_SUMMARY.json", {})


def quality_rows() -> list[dict]:
    return load_csv(RESULTS / "q26_quality" / "FINAL_QUALITY_MATRIX.csv")


def stability() -> dict:
    summary = load_json("/work/qir21/stability/STABILITY_SUMMARY.json", {})
    raw = []
    p = Path("/work/qir21/stability/MIXED_QUEUE_RAW_RESULTS.jsonl")
    if p.exists():
        raw = [json.loads(line) for line in p.read_text().splitlines() if line]
    summary["raw"] = raw
    return summary


def memory_timeline() -> list[dict]:
    p = Path("/work/qir21/memory/MEMORY_TIMELINE.jsonl")
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line]


def memory_pareto() -> list[dict]:
    return load_csv(RESULTS / "q27_memory" / "BF16_MEMORY_PARETO_FRONTIER.csv")


def install_rollback() -> dict:
    return load_json("/work/qir21/install_rollback/ROLLBACK_TEST_RESULTS.json", {})


def faults() -> dict:
    return load_json(RESULTS / "q21_faults" / "TUNABLEOP_FAULT_INJECTION_RESULTS.json", {})


def all_summary() -> dict:
    return {
        "composition": composition_matrix(),
        "composition_numerical": composition_numerical(),
        "high40": high40(),
        "vae": vae_results(),
        "operator": operator(),
        "trajectory": trajectory(),
        "quality": quality_rows(),
        "stability": stability(),
        "memory_timeline": memory_timeline(),
        "memory_pareto": memory_pareto(),
        "install_rollback": install_rollback(),
        "faults": faults(),
    }
