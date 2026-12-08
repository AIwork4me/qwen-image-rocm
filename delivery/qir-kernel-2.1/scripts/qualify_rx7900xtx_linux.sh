#!/bin/bash
# RX 7900 XTX 24GB admission program. On a non-target machine this records
# TARGET_HARDWARE_PENDING and exits 0 without inventing a PASS.
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$PKG/../../.." && pwd)"
PY="${QIR21_PYTHON:-$REPO/.venv-linux-lab/bin/python}"
OUT="${1:-/work/qir21/qualify_rx7900xtx}"
GATE="$OUT/RX7900XTX_PRODUCT_GATE.json"
mkdir -p "$OUT"

TARGET=$("$PY" - <<'PY'
import json, torch
p = torch.cuda.get_device_properties(0)
print(json.dumps({"name": torch.cuda.get_device_name(0), "gfx": p.gcnArchName,
                  "vram_bytes": int(p.total_memory)}))
PY
)
echo "[qir21] observed: $TARGET"
IS_TARGET=$("$PY" - "$TARGET" <<'PY'
import json, sys
t = json.loads(sys.argv[1])
ok = t["gfx"].split(":")[0] == "gfx1100" and 23e9 < t["vram_bytes"] < 26e9
print("yes" if ok else "no")
PY
)
if [[ "$IS_TARGET" != "yes" ]]; then
  cat > "$GATE" <<JSON
{
  "gate": "RX7900XTX_LINUX_PRODUCT_GATE",
  "status": "TARGET_HARDWARE_PENDING",
  "observed": $TARGET,
  "reason": "no physical 24GB gfx1100 RX 7900 XTX was visible",
  "next_steps": [
    "Run this script on the real product machine",
    "Re-enumerate rocBLAS solutions with benchmarks/select_exact_solutions.py",
    "Build a new CSV + validator/hash profile; W7900 IDs are not authorized",
    "Run operator/trajectory/VAE/pixel, 24GB memory and stability gates"
  ]
}
JSON
  echo "[qir21] TARGET_HARDWARE_PENDING (no fake PASS)"
  exit 0
fi

echo "[qir21] physical 24GB target detected"
"$PY" - > "$OUT/HARDWARE_IDENTITY.json" <<'PY'
import json, torch
p = torch.cuda.get_device_properties(0)
print(json.dumps({"device_name": torch.cuda.get_device_name(0), "gfx": p.gcnArchName,
 "vram_bytes": int(p.total_memory), "pci_bdf": f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0",
 "torch": torch.__version__, "hip": torch.version.hip}, indent=1))
PY
set +e
"$PY" "$PKG/scripts/health_check.py" --out "$OUT/health_check_w7900_table_rejection.json"
RC=$?
set -e
if [[ $RC -eq 0 ]]; then
  echo "[qir21] ERROR: W7900 table unexpectedly activated on XTX; refusing" >&2
  exit 6
fi
"$PY" "$PKG/benchmarks/select_exact_solutions.py" \
  --tokens 4096,6912,8160,12288,16512 --out "$OUT/rx7900xtx_solutions.jsonl"
cat > "$GATE" <<JSON
{
  "gate": "RX7900XTX_LINUX_PRODUCT_GATE",
  "status": "TARGET_SPECIFIC_SELECTION_STAGE_COMPLETE_PENDING_NUMERICAL_AND_MEMORY_GATES",
  "observed": $TARGET,
  "w7900_table_rejected": true,
  "next_gate": "Build RX7900XTX CSV, validate every solution bitwise, then run 24/40 trajectory, VAE, pixel, 24GB memory and stability"
}
JSON
echo "[qir21] see $GATE"
