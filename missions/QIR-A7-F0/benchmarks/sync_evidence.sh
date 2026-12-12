#!/usr/bin/env bash
# Sync WSL-side evidence into repo raw_results + generate SHA256SUMS.
set -u
EV=$HOME/qir/a7_f0/evidence
DST=/mnt/c/Users/Rocm/Desktop/Meng/repo/missions/QIR-A7-F0/raw_results
mkdir -p "$DST"
cp -v "$EV"/*.jsonl "$DST/" 2>/dev/null
cp -v "$EV"/E*_result.json "$EV"/E*_worker.log "$DST/" 2>/dev/null
cp -v "$EV"/E0022_triton_cache_files.txt "$EV"/E0022_hsaco_sha256.txt "$EV"/E0022_triton_meta.txt "$DST/" 2>/dev/null
cd "$DST" && sha256sum *.jsonl *.txt *_result.json > SHA256SUMS 2>/dev/null
echo "--- synced ---"; ls -la "$DST" | tail -25
