#!/bin/bash
# Q24 mandatory resolution matrix, one fresh process per arm.
# Usage: bash bench/qir_kernel_21/run_composition_matrix.sh [PHASE]
set -u
cd /work/qwen-image-rocm || exit 1
PY=/opt/work/venv/bin/python
OUT=/work/qir21/compose
LOG=$OUT/driver.log
mkdir -p "$OUT"
PHASE="${1:-main}"

run() {
  local tag="$1" w="$2" h="$3" steps="$4" rounds="$5" order="$6" arms="${7:-A,B,C,D}"     warmup="${8:-1}" extra="${9:-}"
  echo "START $tag $(date -u)" >> "$LOG"
  $PY bench/qir_kernel_21/compose.py \
    --width "$w" --height "$h" --steps "$steps" --rounds "$rounds" --warmup "$warmup" \
    --arms "$arms" --order "$order" --out "$OUT" --tag "$tag" --port 8420 \
    --save-latent $extra >> "$OUT/${tag}.log" 2>&1
  echo "END $tag rc=$? $(date -u)" >> "$LOG"
}

if [ "$PHASE" = "main" ]; then
  run C01-1024x1024-s24 1024 1024 24 2 A,B,C,D
  run C02-1024x1024-s40 1024 1024 40 1 D,C,B,A
  run C03-1536x1152-s24 1536 1152 24 1 A,B,C,D
  run C04-1920x1088-s24 1920 1088 24 1 D,C,B,A
  run C05-2048x1536-s24 2048 1536 24 1 A,B,C,D
  run C06-1536x2048-s24 1536 2048 24 1 D,C,B,A
  run C07-2048x2048-s24 2048 2048 24 1 A,B,C,D
  run C08-2752x1536-s24 2752 1536 24 1 D,C,B,A
elif [ "$PHASE" = "extra1024" ]; then
  run C01b-1024x1024-s24 1024 1024 24 1 D,C,B,A
  run C03b-1536x1152-s24 1536 1152 24 1 D,C,B,A
  run C04b-1920x1088-s24 1920 1088 24 1 A,B,C,D
elif [ "$PHASE" = "high40" ]; then
  run H01-1920x1088-s40 1920 1088 40 1 D,A A,D
  run H02-2048x1536-s40 2048 1536 40 1 A,D A,D
  run H03-2048x2048-s40 2048 2048 40 1 D,A A,D
elif [ "$PHASE" = "trace" ]; then
  run T01-trace-1024x1024-s24 1024 1024 24 1 A,B,C,D A,B,C,D 0 --trace
  run T02-trace-1024x1024-s40 1024 1024 40 1 A,D A,D 0 --trace
  run T03-trace-1920x1088-s40 1920 1088 40 1 A,D A,D 0 --trace
  run T04-trace-2048x1536-s40 2048 1536 40 1 A,D A,D 0 --trace
  run T05-trace-2048x2048-s40 2048 2048 40 1 A,D A,D 0 --trace
elif [ "$PHASE" = "trace24" ]; then
  run T01-trace-1024x1024-s24 1024 1024 24 1 A,B,C,D A,B,C,D 0 --trace
elif [ "$PHASE" = "quality" ]; then
  for P in p2-en-scene p3-poster-text; do
    run "QUAL-$P-1024-s24" 1024 1024 24 1 A,D A,D 0 "" "--cond-path /work/qir21/cond/$P.pt"
  done
elif [ "$PHASE" = "high40b" ]; then
  run H04-1536x1152-s40 1536 1152 40 1 A,D A,D
  run H05-1536x2048-s40 1536 2048 40 1 D,A A,D
  run H06-2752x1536-s40 2752 1536 40 1 A,D A,D
fi
echo "PHASE_DONE $PHASE $(date -u)" >> "$LOG"
