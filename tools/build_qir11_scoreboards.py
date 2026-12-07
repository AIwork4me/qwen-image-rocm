#!/usr/bin/env python3
"""Recompute QIR-KERNEL-1.1 scoreboards from raw records (no hand edits)."""

from __future__ import annotations

import csv
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "bench/results/qir-kernel-1.1"


def w(name, rows, cols):
    with open(B / name, "w", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        cw.writeheader()
        for r in rows:
            cw.writerow(r)
    print("wrote", name, len(rows))


def ab(tag):
    p = B / "ab" / tag / "record.json"
    return json.loads(p.read_text()) if p.exists() else None


def med(xs):
    return round(st.median(xs), 4) if xs else None


# 1. microbench tile scoreboard
sw = json.loads((B / "sweep_gemm.json").read_text())
rows = []
for r in sw:
    rows.append(
        {
            "shape": r["shape"],
            "cfg": r["cfg"],
            "name": r["cname"],
            "median_ms": round(r["ms"], 4),
            "tops": round(r["tops"], 2),
            "speedup_vs_ck": round(r["speedup"], 4),
            "bitwise_vs_ck": r["bitwise"],
            "maxdiff": r["maxdiff"],
        }
    )
w(
    "GEMM_TILE_SCOREBOARD.csv",
    rows,
    ["shape", "cfg", "name", "median_ms", "tops", "speedup_vs_ck", "bitwise_vs_ck", "maxdiff"],
)

# 2. host hotspot ranking from profiler key averages
hot = []
for prof, label in [
    ("int8_base", "int8_1024_base"),
    ("int8_cand2", "int8_1024_cand"),
    ("int8_2048_base", "int8_2048_base"),
    ("int8_2048_cand", "int8_2048_cand"),
    ("bf16_base", "bf16_1024_base"),
    ("bf16_tun2", "bf16_1024_tunable"),
]:
    p = B / "profiles" / prof / "key_averages.json"
    if not p.exists():
        continue
    j = json.loads(p.read_text())
    total = sum(r["self_cuda_ms"] for r in j["key_averages"])
    for r in j["key_averages"][:25]:
        hot.append(
            {
                "profile": label,
                "op": r["key"][:160],
                "calls": r["count"],
                "self_cuda_ms": round(r["self_cuda_ms"], 3),
                "pct_of_profiled_total": round(100 * r["self_cuda_ms"] / total, 2),
            }
        )
w(
    "GPU_KERNEL_HOTSPOT_RANKING.csv",
    hot,
    ["profile", "op", "calls", "self_cuda_ms", "pct_of_profiled_total"],
)

# 3. attention scoreboard
att = []
for tag, label, flag in [
    ("i8_2048_ck", "2048 forced CK all blocks", "--use-ck-attention"),
    ("i8_2048_quad", "2048 quad cross-attention", "--use-quad-cross-attention"),
    ("i8_2048_lowvram", "2048 lowvram", "--lowvram"),
    ("i8_2048_p1", "2048 default (31 CK + 1 flash)", ""),
    ("i8_2048_tiledvae", "2048 default + tiled VAE 512", ""),
    ("i8_2048_tiledvae1024", "2048 default + tiled VAE 1024", ""),
    ("i8_2048_tiledvae1536", "2048 default + tiled VAE 1536", ""),
]:
    r = ab(tag)
    if not r:
        continue
    arm = r["arms"].get("base") or next(iter(r["arms"].values()))
    rs = [x for x in arm["rounds"] if x.get("step_times_s")]
    if not rs:
        continue
    x = rs[0]
    steps = x["step_times_s"]
    cached = [s for s in steps[1:] if s > 0.5]
    att.append(
        {
            "variant": label,
            "flag": flag,
            "dit_s": x.get("ksampler_s"),
            "cached_step_ms": round(1000 * med(cached), 2) if cached else None,
            "vae_s": x.get("vae_decode_s"),
            "wall_s": x["wall_s"],
            "vram_peak_mb": x["vram_peak_mb"],
            "image_sha256": x["image_sha256"],
        }
    )
w(
    "ATTENTION_KERNEL_SCOREBOARD.csv",
    att,
    [
        "variant",
        "flag",
        "dit_s",
        "cached_step_ms",
        "vae_s",
        "wall_s",
        "vram_peak_mb",
        "image_sha256",
    ],
)

# 4. memory Pareto
mem = []
for tag, tile, label in [
    ("i8_2048_p1", 0, "untiled"),
    ("i8_2048_tiledvae", 512, "tiled512"),
    ("i8_2048_tiledvae1024", 1024, "tiled1024"),
    ("i8_2048_tiledvae1536", 1536, "tiled1536"),
]:
    r = ab(tag)
    if not r:
        continue
    arm = r["arms"].get("base") or next(iter(r["arms"].values()))
    rs = [x for x in arm["rounds"] if x.get("step_times_s")]
    if not rs:
        continue
    x = rs[0]
    mem.append(
        {
            "resolution": "2048x2048",
            "vae_mode": label,
            "vae_tile": tile,
            "vram_peak_mb": x["vram_peak_mb"],
            "vae_s": x.get("vae_decode_s"),
            "dit_s": x.get("ksampler_s"),
            "wall_s": x["wall_s"],
            "meets_22gb": x["vram_peak_mb"] <= 22528,
            "performance_cost_vs_untiled_s": None,
        }
    )
base_wall = mem[0]["wall_s"] if mem else None
for m in mem:
    if base_wall:
        m["performance_cost_vs_untiled_s"] = round(m["wall_s"] - base_wall, 3)
w(
    "MEMORY_PARETO_FRONTIER.csv",
    mem,
    [
        "resolution",
        "vae_mode",
        "vae_tile",
        "vram_peak_mb",
        "meets_22gb",
        "vae_s",
        "dit_s",
        "wall_s",
        "performance_cost_vs_untiled_s",
    ],
)

# 5. DIT step scoreboard from A/B
dit = []
for tag, res, model, cfg in [
    ("i8_512_p1", "512x512", "int8", "XOR GEMM"),
    ("i8_1024_p1_v3", "1024x1024", "int8", "XOR GEMM"),
    ("i8_1024_p1_qkvablation", "1024x1024", "int8", "fused QKV + XOR GEMM"),
    ("i8_1024_fused3_base_fusedqkv_gemm", "1024 3-seed AB", "int8", "fused QKV + XOR GEMM"),
    ("i8_1024_fused3_fusedqkv_gemm_base", "1024 3-seed BA", "int8", "fused QKV + XOR GEMM"),
    ("i8_2048_p1", "2048x2048", "int8", "XOR GEMM"),
    ("i8_2048_p1_fusedgemm", "2048x2048", "int8", "fused QKV + XOR GEMM"),
    ("i8_2048_fused3_base_fusedqkv_gemm", "2048 3-seed AB", "int8", "fused QKV + XOR GEMM"),
    ("bf16_1024_p1_v2", "1024x1024", "bf16", "TunableOp"),
    ("bf16_40_p1", "1024x1024 40-step", "bf16", "TunableOp"),
]:
    r = ab(tag)
    if not r:
        continue
    for arm in r["arms"]:
        rs = [
            x for x in r["arms"][arm]["rounds"] if x.get("step_times_s") and x.get("round", 0) > 0
        ]
        if not rs:
            continue
        steps = [x["step_times_s"][-1] for x in rs]
        ditv = [x["ksampler_s"] for x in rs]
        vae = [x["vae_decode_s"] for x in rs]
        dit.append(
            {
                "tag": tag,
                "resolution": res,
                "model": model,
                "arm": arm,
                "candidate": cfg,
                "n": len(rs),
                "cached_step_median_ms": round(1000 * med(steps), 2),
                "dit_median_s": med(ditv),
                "vae_median_s": med(vae),
                "pipeline_median_s": med([a + b for a, b in zip(ditv, vae)]),
                "vram_peak_mb": max(x["vram_peak_mb"] for x in rs),
            }
        )
w(
    "FINAL_DIT_STEP_SCOREBOARD.csv",
    dit,
    [
        "tag",
        "resolution",
        "model",
        "arm",
        "candidate",
        "n",
        "cached_step_median_ms",
        "dit_median_s",
        "vae_median_s",
        "pipeline_median_s",
        "vram_peak_mb",
    ],
)

# 6. QKV ablation
r = ab("i8_1024_p1_qkvablation")
if r:
    rows = []
    base = None
    for arm in ["base", "fusedqkv", "fusedqkv_gemm"]:
        rs = [
            x for x in r["arms"][arm]["rounds"] if x.get("step_times_s") and x.get("round", 0) > 0
        ]
        cached = med([x["step_times_s"][-1] for x in rs])
        ditv = med([x["ksampler_s"] for x in rs])
        if arm == "base":
            base = (cached, ditv)
        rows.append(
            {
                "arm": arm,
                "cached_step_ms": round(1000 * cached, 2),
                "dit_s": ditv,
                "dit_improvement_pct": round(100 * (base[1] - ditv) / base[1], 2) if base else 0,
                "cached_improvement_pct": round(100 * (base[0] - cached) / base[0], 2)
                if base
                else 0,
                "vram_peak_mb": max(x["vram_peak_mb"] for x in rs),
            }
        )
    w(
        "QKV_SHARED_ACTIVATION_ABLATION.csv",
        rows,
        [
            "arm",
            "cached_step_ms",
            "dit_s",
            "dit_improvement_pct",
            "cached_improvement_pct",
            "vram_peak_mb",
        ],
    )

# 7. BF16 recovery
bf = {"torch_default": {}, "tunableop": {}, "rocblas_best": {}, "hipblaslt_best": {}}
for k, f in [("torch_default", "torch_bf16.json"), ("tunableop", "tunableop.json")]:
    for r in json.loads((B / f).read_text()):
        bf[k][r["name"]] = r
if (B / "rocblas_full.log").exists():
    for sec in (B / "rocblas_full.log").read_text().split("=== ")[1:]:
        hdr = sec.split("\n", 1)[0]
        m = re.match(r"rocBLAS (\d+) (\d+) (\d+)", hdr)
        vals = [float(x) for x in re.findall(r"([0-9.]+) TFLOPS", sec)]
        if m and vals:
            bf["rocblas_best"][f"{m.group(1)}x{m.group(2)}x{m.group(3)}"] = {"tflops": max(vals)}
if (B / "hipblaslt_full.log").exists():
    for sec in (B / "hipblaslt_full.log").read_text().split("=== ")[1:]:
        hdr = sec.split("\n", 1)[0]
        m = re.match(r"hipBLASLt (\d+) (\d+) (\d+)", hdr)
        b = re.search(r"BEST algo=\d+ median=[0-9.]+ ms ([0-9.]+) TFLOPS", sec)
        if m and b:
            bf["hipblaslt_best"][f"{m.group(1)}x{m.group(2)}x{m.group(3)}"] = {
                "tflops": float(b.group(1))
            }
rows = []
for name in ["square", "gate_up", "down", "gate_up_2048"]:
    t = bf["torch_default"].get(name, {})
    u = bf["tunableop"].get(name, {})
    rows.append(
        {
            "shape": name,
            "torch_default_tflops": round(t.get("tflops", 0), 2),
            "tunableop_tflops": round(u.get("tflops", 0), 2),
            "improvement_pct": round(
                100 * (u.get("tflops", 0) - t.get("tflops", 0)) / t.get("tflops", 1), 2
            )
            if t
            else None,
        }
    )
for k in ["square", "gate_up", "down"]:
    key = {"square": "4096x4096x4096", "gate_up": "4096x24576x4096", "down": "4096x4096x12288"}[k]
    for src in ["rocblas_best", "hipblaslt_best"]:
        if key in bf[src]:
            rows.append(
                {
                    "shape": k,
                    "torch_default_tflops": rows[[r["shape"] for r in rows].index(k)][
                        "torch_default_tflops"
                    ],
                    "tunableop_tflops": "",
                    "improvement_pct": "",
                    "sweep": src,
                    "sweep_best_tflops": bf[src][key]["tflops"],
                }
            )
w(
    "BF16_RECOVERY_SCOREBOARD.csv",
    rows,
    [
        "shape",
        "torch_default_tflops",
        "tunableop_tflops",
        "improvement_pct",
        "sweep",
        "sweep_best_tflops",
    ],
)

# 8. resolution matrix
mat = []
for f, arm in [("matrix_int8_base.json", "base"), ("matrix_int8_cand.json", "cand")]:
    p = B / f
    if not p.exists():
        continue
    for r in json.loads(p.read_text())["records"]:
        if r.get("step_times_s"):
            mat.append(
                {
                    "arm": arm,
                    "resolution": r["res"],
                    "dit_s": r["ksampler_s"],
                    "cached_step_ms": round(1000 * r["step_times_s"][-1], 2),
                    "vae_s": r["vae_decode_s"],
                    "wall_s": r["wall_s"],
                    "vram_peak_mb": r["vram_peak_mb"],
                }
            )
w(
    "RESOLUTION_MATRIX.csv",
    mat,
    ["arm", "resolution", "dit_s", "cached_step_ms", "vae_s", "wall_s", "vram_peak_mb"],
)

# 9. numerical quality
q = json.loads((B / "quality_bf16_i8.json").read_text())
rows = []
for k, v in q.items():
    if isinstance(v, dict) and ("ssim" in v or "pixel_equal" in v):
        rows.append(
            {
                "comparison": k,
                "pixel_equal": v.get("pixel_equal"),
                "mae": v.get("mae"),
                "psnr_db": v.get("psnr"),
                "ssim": v.get("ssim"),
                "lpips_alex": v.get("lpips_alex"),
                "ocr_text": (q.get(k + "_ocr", {}) or {}).get("text")
                if isinstance(q.get(k + "_ocr", {}), dict)
                else None,
            }
        )
w(
    "NUMERICAL_QUALITY_SCOREBOARD.csv",
    rows,
    ["comparison", "pixel_equal", "mae", "psnr_db", "ssim", "lpips_alex", "ocr_text"],
)
print("done")
