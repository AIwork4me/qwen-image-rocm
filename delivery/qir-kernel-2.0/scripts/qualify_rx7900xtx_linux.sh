#!/bin/bash
# RX 7900 XTX 24GB Linux admission program.
#
# The mission had no physical RX 7900 XTX.  On a machine without one this
# script writes TARGET_HARDWARE_PENDING and exits 0 without inventing a PASS.
# On a real 24GB gfx1100 card it re-enumerates rocBLAS solutions instead of
# copying the W7900 CSV, then runs the frozen A/B and pixel gate.
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$PKG/../.." && pwd)"
PY="${QIR20_PYTHON:-$REPO/.venv-linux-lab/bin/python}"
OUT="${1:-$REPO/bench/results/qir-kernel-2.0/qualify_rx7900xtx}"
GATE="$PKG/evidence/RX7900XTX_PRODUCT_GATE.json"
mkdir -p "$OUT"

TARGET=$("$PY" - <<'PY'
import json, torch
p = torch.cuda.get_device_properties(0)
print(json.dumps({"gfx": p.gcnArchName, "vram_bytes": int(p.total_memory),
                  "name": torch.cuda.get_device_name(0)}))
PY
)
echo "[qir20] target: $TARGET"
IS_TARGET=$("$PY" - <<PY
import json
t = json.loads('''$TARGET''')
print("yes" if t["gfx"].split(":")[0] == "gfx1100" and 24e9 < t["vram_bytes"] < 26e9 else "no")
PY
)

if [[ "$IS_TARGET" != "yes" ]]; then
  cat > "$GATE" <<JSON
{
  "gate": "RX7900XTX_PRODUCT_GATE",
  "status": "TARGET_HARDWARE_PENDING",
  "observed_target": $TARGET,
  "reason": "no physical AMD Radeon RX 7900 XTX 24GB gfx1100 device was visible",
  "actions": [
    "Run this script on the real product machine",
    "Re-enumerate rocBLAS solutions with benchmarks/select_exact_solutions.py",
    "Run 24/40-step frozen A/B and decoded-pixel equality",
    "Run 24GB memory and 16h stability plans"
  ]
}
JSON
  echo "[qir20] TARGET_HARDWARE_PENDING (no fake PASS)"
  exit 0
fi

echo "[qir20] physical RX 7900 XTX detected; re-enumerating solutions"
"$PY" "$PKG/scripts/health_check.py" | tee "$OUT/health_check.txt"
# Never reuse the W7900 CSV: build the target-specific lookup table.
"$PY" "$PKG/benchmarks/select_exact_solutions.py" \
  --tokens 4096,6912,8160,12288,16512 \
  --out "$OUT/rx7900xtx_solutions.jsonl"

"$PY" "$PKG/benchmarks/run_ab_test.py" --width 1024 --height 1024 --steps 24 \
  --seed 42 --out "$OUT/ab_1024_s24" --port "${QIR20_PORT:-8232}"

cat > "$GATE" <<JSON
{
  "gate": "RX7900XTX_PRODUCT_GATE",
  "status": "AUTOMATED_STAGE_COMPLETE_PENDING_INDEPENDENT_REVIEW",
  "observed_target": $TARGET,
  "note": "A selection summary was produced; admit only after the target-specific CSV passes validator, pixel-trajectory and 24GB memory gates."
}
JSON
echo "[qir20] see $GATE"
