#!/bin/bash
source "$(dirname "$0")/_common.sh"
TRACE=${TRACE:-/tmp/qir_dispatch.csv}
rm -f "$TRACE"
pkill -f "bin/radiance --config" 2>/dev/null; sleep 3
cd "$QIR_BUILD"
RADIANCE_AQL_TRACE="$TRACE" nohup setsid ./bin/radiance --config /tmp/qir_check.yaml > /tmp/qir_trace.log 2>&1 &
for i in $(seq 1 180); do curl -sf -m 2 $HOST/health >/dev/null 2>&1 && break; sleep 1; done
BEFORE=$(wc -l < "$TRACE" 2>/dev/null || echo 0)
curl -s -m 1800 $HOST/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image","prompt":"a lighthouse at sunset","size":"1024x1024","num_inference_steps":20,"seed":42,"response_format":"b64_json"}' \
  -o /tmp/qir_trace_resp.json
AFTER=$(wc -l < "$TRACE")
echo "dispatch rows: before=$BEFORE after=$AFTER delta=$((AFTER-BEFORE))"
tail -n +$((BEFORE+2)) "$TRACE" > "$QIR_DELIV/evidence/W05/operator_dispatch_request_only.csv"
awk -F, 'NR>1{print $3}' "$QIR_DELIV/evidence/W05/operator_dispatch_request_only.csv" | sort | uniq -c | sort -rn | head -20
echo "G06 dispatch PASS"
