#!/bin/bash
# 03_prepare_models.sh -- download/reuse IQ8R and verify its hash.
source "$(dirname "$0")/_common.sh"
mkdir -p "$MODEL_DIR"
if [ -s "$MODEL_FILE" ]; then
  log "model exists, verifying (no overwrite): $MODEL_FILE"
else
  URL=https://hf-mirror.com/StillDeadcode/radiance-qwen-image-2.1-iq8r/resolve/main/qwen-image-2.1-iq8r.rad
  log "downloading $URL"
  if command -v aria2c >/dev/null; then
    aria2c -x8 -s8 -c --file-allocation=none -d "$MODEL_DIR" -o "$(basename "$MODEL_FILE")" "$URL" 2>&1 | tee -a "$LOG"
  else
    curl -L -C - --retry 3 -o "$MODEL_FILE" "$URL" 2>&1 | tee -a "$LOG"
  fi
fi
sz=$(stat -c %s "$MODEL_FILE")
[ "$sz" = "$MODEL_BYTES" ] || fail "size mismatch: $sz != $MODEL_BYTES" 16
sha=$(sha256sum "$MODEL_FILE" | awk '{print $1}')
[ "$sha" = "$MODEL_SHA256" ] || fail "sha256 mismatch: $sha" 17
log "model sha256 OK: $sha"
if [ -x "$RADIANCE_SRC/build/bin/rad-info" ]; then
  "$RADIANCE_SRC/build/bin/rad-info" --meta "$MODEL_FILE" 2>&1 | tee -a "$LOG" | head -20
fi
log "03 PASS"
