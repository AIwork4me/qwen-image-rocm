#!/usr/bin/env bash
# Phase G (FAC24-26) — static attribution evidence (CPU-only).
# Collects compiler metadata for the three competing kernels:
#  A7:   triton cache .json (stages/warps) + hsaco ELF notes (vgprs/lds)
#  FA02: triton cache .json + hsaco ELF notes
#  FA05: built .so disassembly stats (vgpr/spill via llvm-objdump if available)
set -uo pipefail
OUT=~/qir/a7_fa2/evidence/attribution
mkdir -p "$OUT"
LLVM=~/qir/bf16/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/llvm/bin
TC=~/qir/a7_fa2/triton_cache
python3 - <<'EOF' > ~/qir/a7_fa2/evidence/attribution/triton_kernel_meta.json
import json, os, re
from pathlib import Path
out = {"cache_dir": os.path.expanduser("~/qir/a7_fa2/triton_cache"), "kernels": []}
cache = Path(out["cache_dir"])
if cache.exists():
    for d in sorted(cache.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:60]:
        meta_f = None
        for f in d.iterdir():
            if f.suffix == ".json":
                meta_f = f
                break
        hsaco = None
        for f in d.iterdir():
            if f.suffix in (".hsaco", ".cubin"):
                hsaco = f
                break
        if not meta_f:
            continue
        try:
            m = json.loads(meta_f.read_text())
        except Exception:
            continue
        nm = str(m.get("name", ""))
        if "attn" not in nm and "fa" not in nm.lower() and "factorial" not in nm:
            continue
        rec = {"kernel": nm, "target": str(m.get("target"))[:80],
               "num_warps": m.get("num_warps"), "num_stages": m.get("num_stages"),
               "shared": m.get("shared"), "hash": d.name[:16]}
        if hsaco:
            data = hsaco.read_bytes()
            m_vgpr = re.findall(rb'"vgprs":\s*(\d+)', data) or re.findall(rb'\.vgprs\s+(\d+)', data) or re.findall(rb'vgpr_count[=:]\s*(\d+)', data)
            m_sgpr = re.findall(rb'"sgprs":\s*(\d+)', data) or re.findall(rb'\.sgprs\s+(\d+)', data)
            m_lds = re.findall(rb'"sgpr_count_spill"[^}]*', data)
            rec["hsaco_vgprs"] = [int(x) for x in m_vgpr[:4]]
            rec["hsaco_sgprs"] = [int(x) for x in m_sgpr[:4]]
            rec["hsaco_size"] = len(data)
            if b"gfx1100" in data:
                rec["target_confirmed"] = "gfx1100"
        out["kernels"].append(rec)
        if len(out["kernels"]) >= 12:
            break
print(json.dumps(out, indent=1))
EOF
echo "--- FA05 .so note scan ---"
if [ -x "$LLVM/llvm-objdump" ]; then
  "$LLVM/llvm-objdump" --section-headers ~/qir/a7_fa2/build/fa05/flash_attn_wmma.so 2>/dev/null | head -15 > "$OUT/fa05_sections.txt"
  strings -a ~/qir/a7_fa2/build/fa05/flash_attn_wmma.so | grep -E "vgpr|sgpr|\.amdgpu" | head -10 > "$OUT/fa05_amdgpu_notes.txt" || true
fi
echo done
