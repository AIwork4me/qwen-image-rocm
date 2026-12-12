#!/bin/bash
# QAF01 preflight: GPU health snapshot (read-only)
export HSA_ENABLE_DXG_DETECTION=1
echo "=== date ==="; date -u
echo "=== free_vram ==="
timeout 30 ~/qir/w01/free_vram 2>&1 || echo "free_vram tool failed"
echo "=== rocm-smi ==="
timeout 30 rocm-smi --showproductname --showdriverversion --showmeminfo vram --showtemp --showpower --showclocks 2>&1 | head -40 || echo "rocm-smi failed"
echo "=== GPU processes ==="
timeout 30 rocm-smi --showpids 2>&1 | head -20 || true
echo "=== kernel ==="; uname -r
echo "=== uptime ==="; uptime
