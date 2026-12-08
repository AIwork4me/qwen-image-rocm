#!/bin/bash
# Bounded W7900 reference qualification. Produces real receipts; any failed
# numerical gate returns non-zero.
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$PKG/../../.." && pwd)"
PY="${QIR21_PYTHON:-$REPO/.venv-linux-lab/bin/python}"
OUT="${1:-/work/qir21/qualify_w7900}"
mkdir -p "$OUT"

echo "[qir21] platform identity"
"$PY" - "$OUT" <<'PY'
import json, sys, torch
from pathlib import Path
out = Path(sys.argv[1])
p = torch.cuda.get_device_properties(0)
ident = {
 "device_name": torch.cuda.get_device_name(0),
 "gfx": p.gcnArchName,
 "vram_bytes": int(p.total_memory),
 "compute_units": int(p.multi_processor_count),
 "device_uuid": str(p.uuid),
 "pci_bdf": f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0",
 "torch": torch.__version__,
 "hip": torch.version.hip,
 "torch_git_version": torch.version.git_version,
}
(out / "HARDWARE_IDENTITY.json").write_text(json.dumps(ident, indent=1))
print(json.dumps(ident, indent=1))
PY

QIR21_COMFYUI_DIR="${QIR21_COMFYUI_DIR:-}" "$PY" "$PKG/scripts/health_check.py" \
  --out "$OUT/health_check.json"
"$PY" "$REPO/bench/qir_kernel_21/operator_verify.py" \
  --capture-dir "${QIR21_CAPTURE_DIR:-}" --out "$OUT/operator_verify.json" --verbose
LATENT="${QIR21_VAE_LATENT:-}"
if [[ -n "$LATENT" ]]; then
  "$PY" "$REPO/bench/qir_kernel_21/vae_compare.py" --latent "$LATENT" \
    --out "$OUT/vae_compare" --iters 3
fi
if [[ "${QIR21_FULL:-0}" == "1" ]]; then
  "$PY" "$REPO/bench/qir_kernel_21/compose.py" --width 1024 --height 1024 --steps 24 \
    --rounds 1 --warmup 1 --arms A,D --order A,D --out "$OUT" --tag ab_1024_s24 --save-latent
fi
echo "[qir21] W7900 qualification receipts -> $OUT"
