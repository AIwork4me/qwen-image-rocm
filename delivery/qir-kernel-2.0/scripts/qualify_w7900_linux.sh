#!/bin/bash
# One-command W7900 Linux qualification for the QIR-2.0 exact GEMM candidate.
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$PKG/../.." && pwd)"
PY="${QIR20_PYTHON:-$REPO/.venv-linux-lab/bin/python}"
OUT="${1:-$REPO/bench/results/qir-kernel-2.0/qualify_w7900}"
GATE="$PKG/evidence/W7900_PRODUCT_GATE.json"
mkdir -p "$OUT"

"$PY" - <<'PY'
import json, torch
p = torch.cuda.get_device_properties(0)
info = {"gfx": p.gcnArchName, "vram_bytes": int(p.total_memory),
        "name": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "hip": torch.version.hip}
print(json.dumps(info, indent=2))
if p.gcnArchName.split(":")[0] != "gfx1100" or not (51e9 < p.total_memory < 52e9):
    raise SystemExit("not a qualified W7900-class gfx1100 48GiB device")
PY

"$PY" "$PKG/scripts/health_check.py" | tee "$OUT/health_check.txt"
"$PY" "$PKG/benchmarks/run_ab_test.py" --width 1024 --height 1024 --steps 24 \
  --seed 42 --out "$OUT/ab_1024_s24" --port "${QIR20_PORT:-8231}"
"$PY" "$PKG/benchmarks/run_ab_test.py" --width 1024 --height 1024 --steps 40 \
  --seed 42 --out "$OUT/ab_1024_s40" --port "${QIR20_PORT:-8231}"

"$PY" - <<PY
import json, statistics
from pathlib import Path
import numpy as np
from PIL import Image
out = Path("$OUT")
runs = {}
for tag in ("ab_1024_s24", "ab_1024_s40"):
    d = out / tag
    def px(name):
        p = d / name
        return np.asarray(Image.open(p).convert("RGB"))
    base = json.loads((d / "record_base.json").read_text())["rounds"][-1]
    exact = json.loads((d / "record_exact.json").read_text())["rounds"][-1]
    bp = d / f"base_r{base['round']}.png"
    ep = d / f"exact_r{exact['round']}.png"
    pixel_exact = bool(np.array_equal(px(bp.name), px(ep.name)))
    red = 100.0 * (1.0 - exact["ksampler_s"] / base["ksampler_s"])
    runs[tag] = {"pixel_exact": pixel_exact, "ksampler_s_base": base["ksampler_s"],
                 "ksampler_s_exact": exact["ksampler_s"], "reduction_pct": round(red, 3)}
ok = all(r["pixel_exact"] and r["reduction_pct"] >= 5.0 for r in runs.values())
verdict = {
    "gate": "W7900_PRODUCT_GATE",
    "device": "gfx1100 48GiB W7900-class",
    "runs": runs,
    "quality_class": "EXACT_PIXEL" if all(r["pixel_exact"] for r in runs.values()) else "NOT_ESTABLISHED",
    "performance_verdict": "PASS" if ok else "NOT_ESTABLISHED",
    "product_status": "W7900_QUALIFIED" if ok else "NOT_ESTABLISHED",
    "limitations": ["full 40-step six-resolution matrix incomplete",
                    "human review pending", "RX 7900 XTX not tested"],
}
Path("$GATE").write_text(json.dumps(verdict, indent=2) + "\\n")
print(json.dumps(verdict, indent=2))
raise SystemExit(0 if ok else 1)
PY
