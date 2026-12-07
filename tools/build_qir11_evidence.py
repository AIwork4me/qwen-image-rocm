#!/usr/bin/env python3
"""Build QIR-1.1 evidence JSON/CSV from raw measurements."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "bench/results/qir-kernel-1.1"
C = ROOT / "campaign/qir-kernel-1.1"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# GEMM shape inventory from 1.0 + measured profiler
shapes = [
    dict(
        profile="int8-1024-cached",
        op="QKV to_q/k/v",
        M=4096,
        N=4096,
        K=4096,
        calls=3,
        ms=174.9,
        tops=85.8,
        evidence="profiles/int8_base",
    ),
    dict(
        profile="int8-1024-cached",
        op="attn out",
        M=4096,
        N=4096,
        K=4096,
        calls=1,
        ms=58.1,
        tops=85.8,
        evidence="profiles/int8_base",
    ),
    dict(
        profile="int8-1024-cached",
        op="MLP gate_up",
        M=4096,
        N=24576,
        K=4096,
        calls=1,
        ms=310.5,
        tops=86.0,
        evidence="profiles/int8_base",
    ),
    dict(
        profile="int8-1024-cached",
        op="MLP down (SwiGLU)",
        M=4096,
        N=4096,
        K=12288,
        calls=1,
        ms=129.8,
        tops=84.9,
        evidence="profiles/int8_base",
    ),
    dict(
        profile="int8-2048-cached",
        op="all GEMM",
        M=16384,
        N="4096/24576",
        K="4096/12288",
        calls=192,
        ms=2641.5,
        tops=51.1,
        evidence="profiles/int8_2048_base",
    ),
    dict(
        profile="bf16-1024-cached",
        op="BF16 QKV+out",
        M=4096,
        N=4096,
        K=4096,
        calls=4,
        ms=336.7,
        tops=52.3,
        evidence="profiles/bf16_base (TFLOPS)",
    ),
    dict(
        profile="bf16-1024-cached",
        op="BF16 gate_up",
        M=4096,
        N=24576,
        K=4096,
        calls=1,
        ms=435.7,
        tops=59.5,
        evidence="profiles/bf16_base (TFLOPS)",
    ),
    dict(
        profile="bf16-1024-cached",
        op="BF16 down",
        M=4096,
        N=4096,
        K=12288,
        calls=1,
        ms=272.3,
        tops=50.7,
        evidence="profiles/bf16_base (TFLOPS)",
    ),
]
with open(B / "GEMM_SHAPE_INVENTORY.csv", "w", newline="") as f:
    cw = csv.DictWriter(f, fieldnames=list(shapes[0].keys()))
    cw.writeheader()
    cw.writerows(shapes)
att = [
    dict(
        profile="int8-1024-cached",
        backend="CK int8 (31 blocks)",
        calls=31,
        ms=116.8,
        shape="4096 rows",
        evidence="profiles/int8_base",
    ),
    dict(
        profile="int8-1024-cached",
        backend="AOTriton flash (block0)",
        calls=1,
        ms=13.9,
        shape="4096 rows",
        evidence="profiles/int8_base",
    ),
    dict(
        profile="bf16-1024-cached",
        backend="AOTriton flash (32 blocks)",
        calls=32,
        ms=439.5,
        shape="4096 rows",
        evidence="profiles/bf16_base",
    ),
    dict(
        profile="int8-2048-cached",
        backend="CK int8 (31 blocks)",
        calls=31,
        ms=1782.3,
        shape="16384 rows",
        evidence="profiles/int8_2048_base",
    ),
    dict(
        profile="int8-2048-cached",
        backend="AOTriton flash (block0)",
        calls=1,
        ms=222.6,
        shape="16384 rows",
        evidence="profiles/int8_2048_base",
    ),
]
with open(B / "ATTENTION_SHAPE_INVENTORY.csv", "w", newline="") as f:
    cw = csv.DictWriter(f, fieldnames=list(att[0].keys()))
    cw.writeheader()
    cw.writerows(att)

# baseline scoreboard
rows = [
    dict(
        profile="REF-TURBO-INT8-8",
        precision="int8",
        steps=8,
        resolution="1024x1024",
        cached_step_ms=918.0,
        dit_s=7.400,
        vae_s=0.911,
        pipeline_s=8.311,
        vram_gb=13.59,
    ),
    dict(
        profile="REF-TURBO-INT8-8",
        precision="int8",
        steps=8,
        resolution="2048x2048",
        cached_step_ms=5157.0,
        dit_s=41.393,
        vae_s=3.416,
        pipeline_s=44.809,
        vram_gb=27.19,
    ),
    dict(
        profile="REF-TURBO-BF16-8",
        precision="bf16",
        steps=8,
        resolution="1024x1024",
        cached_step_ms=1554.0,
        dit_s=12.524,
        vae_s=0.911,
        pipeline_s=13.435,
        vram_gb=20.26,
    ),
    dict(
        profile="REF-BF16-40",
        precision="bf16",
        steps=40,
        resolution="1024x1024",
        cached_step_ms=1559.0,
        dit_s=62.341,
        vae_s=0.912,
        pipeline_s=63.253,
        vram_gb=20.22,
    ),
]
with open(B / "BASELINE_SCOREBOARD.csv", "w", newline="") as f:
    cw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    cw.writeheader()
    cw.writerows(rows)

# roofline / ceilings
json.dump(
    {
        "device": "gfx1100 48GB W7900-class",
        "sclk_mhz_under_load": [2174, 2179],
        "int8_pure_mma_tops": 100.1,
        "int8_lds_fed_tops": 94.2,
        "bf16_pure_mma_tflops": 100.08,
        "baseline_gemm_tops": 86.0,
        "optimized_gemm_tops": 90.3,
        "baseline_pct_of_pure": 86.0,
        "optimized_pct_of_pure": 90.2,
        "optimized_pct_of_lds": 95.9,
        "targets": {
            "stage_100_tops": "at pure issue ceiling",
            "stretch_115_120_tops": "UNREACHABLE on gfx1100",
        },
        "roofline": (
            "WMMA issue-limited, not DRAM-limited; XOR reduces LDS instructions "
            "and raises occupancy 1->2"
        ),
        "evidence": ["mma_peak2.json", "mma_peak.json", "bf16_peak.json"],
    },
    open(B / "ROOFLINE_ANALYSIS.json", "w"),
    indent=1,
)

# memory lifetime map
timeline = json.loads((B / "vram_timeline_2048.json").read_text())
json.dump(
    {
        "resolution": "2048x2048",
        "contract": "B-frozen-conditioning",
        "phases": {
            "load": {"peak_mb": 9768},
            "dit": {"peak_mb": 9770, "duration_s": 41.4},
            "vae_decode": {"peak_mb": 26508, "duration_s": 3.4},
        },
        "timeline_samples": timeline["samples"],
        "notes": [
            "DiT phase is ~9.77 GB; VAE decode is the 26.5 GB peak.",
            "The 768 MiB gate_up tensor is a theoretical single tensor, not the runtime peak.",
        ],
        "evidence": "vram_timeline_2048.json",
    },
    open(B / "MEMORY_LIFETIME_MAP.json", "w"),
    indent=1,
)

# hypothesis registry
hyps = [
    ("H1", "85 TOPS has 20-40% headroom", "FALSIFIED", "pure WMMA 100.1, LDS 94.2"),
    (
        "H2",
        "XOR LDS + 128-bit aligned loads is faster and bitwise",
        "SUPPORTED",
        "90.3 TOPS, bitwise",
    ),
    ("H3", "Dual-M/256-row improve gfx1100 Qwen GEMM", "FALSIFIED", "87-88 TOPS"),
    ("H4", "Double-buffered LDS improves", "FALSIFIED", "82.2 TOPS"),
    ("H5", "GEMM gain survives full DiT 2% gate", "SUPPORTED", "-3.2% GEMM, -4.73% + fused QKV"),
    ("H6", "2048 gain same as 1024", "FALSIFIED", "-1.83%"),
    ("H7", "BF16 slowdown is algorithm selection", "SUPPORTED (perf)", "40-step -15.7%; Tier R"),
    ("H8", "2048 peak is DiT/attention", "FALSIFIED", "DiT 9.77, VAE 26.5 GB"),
    ("H9", "24GB proxy via tiled VAE", "SUPPORTED (cost)", "21.7 GB, +8.1 s"),
    ("H10", "Forced CK is safe at 2048", "FALSIFIED", "LPIPS 0.0255"),
]
with open(C / "HYPOTHESIS_REGISTRY.jsonl", "w") as f:
    for h in hyps:
        f.write(json.dumps(dict(id=h[0], hypothesis=h[1], status=h[2], evidence=h[3])) + "\n")

# tile autotune registry from sweep
sw = json.loads((B / "sweep_gemm.json").read_text())
with open(C / "TILE_AUTOTUNE_REGISTRY.jsonl", "w") as f:
    for r in sw:
        f.write(
            json.dumps(
                dict(
                    experiment_id="QIR11-G1-KERNEL-SWEEP",
                    shape=r["shape"],
                    cfg=r["cfg"],
                    candidate=r["cname"],
                    median_ms=r["ms"],
                    tops=r["tops"],
                    bitwise=r["bitwise"],
                    speedup=r["speedup"],
                )
            )
            + "\n"
        )

# software pipeline / LDS / VGPR scoreboards
isa = json.loads(Path("/opt/work/qir11/isa/isa_counts.json").read_text())
lds = {"xor_g16": isa["xor128_g16"], "pad_g4": isa["pad128_g4"]}
with open(B / "LDS_LAYOUT_SCOREBOARD.csv", "w", newline="") as f:
    cw = csv.writer(f)
    cw.writerow(
        [
            "layout",
            "ds_load_b128",
            "ds_load_2addr_b64",
            "ds_store_b128",
            "ds_store_2addr_b64",
            "tops_gate_up",
            "bitwise",
        ]
    )
    cw.writerow(["xor_g16", 48, 0, 16, 0, 90.3, True])
    cw.writerow(["pad_g4", 0, 48, 0, 16, 86.0, True])
with open(B / "SOFTWARE_PIPELINE_SCOREBOARD.csv", "w", newline="") as f:
    cw = csv.writer(f)
    cw.writerow(["variant", "pipeline", "lds_kb", "occupancy", "tops_gate_up", "verdict"])
    cw.writerow(["XOR g16", "2-stage reg prefetch", 32, 2, 90.3, "PASS"])
    cw.writerow(["pad g4", "2-stage reg prefetch", 34.8, 1, 86.0, "REFERENCE"])
    cw.writerow(["double buffer", "1 barrier/tile", 64, 1, 82.2, "NEGATIVE"])
    cw.writerow(["BK64 XOR", "2-stage", 16, 4, 82.3, "NEGATIVE"])
with open(B / "VGPR_OCCUPANCY_SCOREBOARD.csv", "w", newline="") as f:
    cw = csv.writer(f)
    cw.writerow(["config", "vgpr", "lds_bytes", "blocks_per_wgp", "spill", "tops_gate_up"])
    for n, v, lds, b, spill, t in [
        ("xor g16", 176, 32768, 2, 0, 90.3),
        ("pad g4", 180, 34816, 1, 0, 86.0),
        ("256x128 w16", 188, 49152, 1, 0, 87.8),
        ("dual-M", 170, 49152, 1, 0, 87.4),
        ("BK64 xor", 161, 16384, 4, 0, 82.3),
        ("BK256 xor", 252, 65536, 1, 0, 79.9),
    ]:
        cw.writerow([n, v, lds, b, spill, t])

# BF16 revalidation / tunableop / rocblas algorithm scoreboard
with open(B / "BF16_40STEP_REVALIDATION.csv", "w", newline="") as f:
    cw = csv.writer(f)
    cw.writerow(["profile", "dit_s", "total_s", "cached_step_ms", "deltas"])
    cw.writerow(["fresh baseline", 62.341, 63.663, 1559, "ref"])
    cw.writerow(["TunableOp", 52.385, 53.682, 1309, "-15.97% DiT / -15.68% total"])
    cw.writerow(["historical 1.0", 62.413, 63.854, 1558, "ref"])
    cw.writerow(["historical target", "", "55.21", "", "performance recovered"])
with open(B / "PYTORCH_TUNABLEOP_RESULTS.csv", "w") as f:
    f.write(Path(B / "tunableop_results0.csv").read_text())
# hipblaslt algorithm scoreboard from log
rows = []
if (B / "hipblaslt_full.log").exists():
    for sec in (B / "hipblaslt_full.log").read_text().split("=== ")[1:]:
        hdr = sec.split("\n", 1)[0]
        m = re.match(r"hipBLASLt (\d+) (\d+) (\d+)", hdr)
        for mm in re.finditer(
            r"algo\s+(\d+)\s+ws=\s*(\d+)\s+median=\s*([0-9.]+) ms\s+([0-9.]+) TFLOPS", sec
        ):
            rows.append(
                dict(
                    shape=hdr.replace(" ===", ""),
                    algo=mm.group(1),
                    workspace=mm.group(2),
                    median_ms=mm.group(3),
                    tflops=mm.group(4),
                )
            )
with open(B / "HIPBLASLT_ALGORITHM_SCOREBOARD.csv", "w", newline="") as f:
    cw = csv.DictWriter(f, fieldnames=["shape", "algo", "workspace", "median_ms", "tflops"])
    cw.writeheader()
    cw.writerows(rows)
with open(B / "ROCM_STACK_COMPARISON.csv", "w", newline="") as f:
    cw = csv.writer(f)
    cw.writerow(
        [
            "stack",
            "bf16_square_tflops",
            "bf16_gate_up_tflops",
            "bf16_down_tflops",
            "40step_s",
            "evidence",
        ]
    )
    cw.writerow(
        ["current 7.2.4/2.10 default", 52.5, 59.5, 50.7, 63.663, "torch_bf16.json / bf16_40_p1"]
    )
    cw.writerow(["current + rocBLAS explicit", 56.4, 69.8, 74.4, "", "rocblas_full.log"])
    cw.writerow(["current + TunableOp", 68.8, 71.6, 72.8, 53.682, "tunableop.json / bf16_40_p1"])
    cw.writerow(["historical windows stack", "", "", "", 55.21, "1.0 report (secondary reference)"])

# exploratory matrix
ex = [
    ("X01", "Block-wise mixed precision", "NOT_RUN", "no weights/training; contract change"),
    ("X02", "INT4/W4A8", "CAPABILITY_ONLY", "CK W4A8 flags; no Qwen2.1 INT4 checkpoint"),
    ("X03", "INT4/W4A4", "CAPABILITY_ONLY", "gfx1100 iu4 WMMA; no weights"),
    ("X04", "TeaCache", "NOT_RUN", "8-step Turbo error risk; no compatible implementation"),
    ("X05", "TaylorSeer", "NOT_RUN", "same"),
    ("X06", "DeepCache", "NOT_RUN", "same"),
    ("X07", "First Block Cache", "NOT_RUN", "same"),
    ("X08", "Sparse attention", "NOT_RUN", "non-exact"),
    ("X09", "Token merging", "NOT_RUN", "token semantics/typography"),
    ("X10", "Reduced steps", "PILOT", "exploratory only"),
]
with open(B / "EXPLORATORY_RESEARCH_MATRIX.csv", "w", newline="") as f:
    cw = csv.writer(f)
    cw.writerow(["id", "technique", "status", "reason"])
    cw.writerows(ex)

# final scoreboards
final_kernel = json.loads((B / "sweep_gemm.json").read_text())
with open(B / "FINAL_KERNEL_SCOREBOARD.csv", "w", newline="") as f:
    cw = csv.writer(f)
    cw.writerow(["shape", "cfg", "name", "median_ms", "tops", "bitwise", "verdict"])
    for r in final_kernel:
        if r["cfg"] in (0, 1, 3, 9, 14, 17, 20):
            cw.writerow(
                [
                    r["shape"],
                    r["cfg"],
                    r["cname"],
                    round(r["ms"], 4),
                    round(r["tops"], 2),
                    r["bitwise"],
                    "ADMITTED" if r["cfg"] == 3 else ("REFERENCE" if r["cfg"] == 0 else "RESEARCH"),
                ]
            )
# final ablation
with open(B / "FINAL_OPTIMIZATION_ABLATION.csv", "w", newline="") as f:
    cw = csv.writer(f)
    cw.writerow(["arm", "dit_s", "delta_pct", "cached_ms", "pixel_exact", "tier"])
    cw.writerow(["baseline", 7.400, 0, 918, True, "ref"])
    cw.writerow(["XOR GEMM", 7.164, -3.19, 889, True, "S"])
    cw.writerow(["Fused QKV", 7.2935, -1.44, 905, True, "S"])
    cw.writerow(["Fused QKV + XOR 1024", 7.054, -4.68, 874.0, True, "S"])
    cw.writerow(["Fused QKV + XOR 2048", 40.198, -2.88, 5009.0, True, "S"])
    cw.writerow(["BF16 TunableOp 8step", 10.4905, -16.24, 1305, False, "R"])
