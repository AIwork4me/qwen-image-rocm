#!/bin/bash
source "$(dirname "$0")/_common.sh"
say "config"
cat > /tmp/qir_check.yaml <<EOF
server:
  host: 127.0.0.1
  port: ${PORT:-8000}
  log: debug   # the loader's plugin lines are debug-level; 04 reads them
  radiance-home: $RADIANCE_HOME
models:
  qwen-image:
    model: $QIR_MODEL
    tp: 1
EOF
stop_server
wait_vram || true
say "runtime start"
start_server /tmp/qir_check.log || die "server did not come up"
grep -q '"resident"' /tmp/qir_health.json || die "model not resident"
grep -E "AQL backend|no /dev/kfd|holding" /tmp/qir_check.log
echo "G02 runtime PASS"