#!/bin/bash
source "$(dirname "$0")/_common.sh"
say "runtime start"
cat > /tmp/qir_check.yaml <<EOF
server:
  host: 127.0.0.1
  port: ${PORT:-8000}
  log: info
  radiance-home: $RADIANCE_HOME
models:
  qwen-image:
    model: $QIR_MODEL
    tp: 1
EOF
cd "$QIR_BUILD"
nohup setsid ./bin/radiance --config /tmp/qir_check.yaml > /tmp/qir_check.log 2>&1 &
for i in $(seq 1 180); do
  if curl -sf -m 2 $HOST/health > /tmp/qir_health.json 2>/dev/null; then
    echo "health: $(cat /tmp/qir_health.json)"; break
  fi
  pgrep -f "bin/radiance --config" >/dev/null || { tail -20 /tmp/qir_check.log; die "server died"; }
  sleep 1
done
grep -q '"resident"' /tmp/qir_health.json || die "model not resident"
grep -E "AQL backend|no /dev/kfd|holding" /tmp/qir_check.log
echo "G02 runtime PASS"
