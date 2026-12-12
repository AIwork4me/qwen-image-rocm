#!/usr/bin/env bash
# Supervised runner for MISSION QIR-A7-F0 (adapts QIR-BF16-1.2-FINAL run_exp.sh).
#   usage: run_qaf.sh E00xx [timeout_min]
# Requires work/qaf/spec_<E>.json and job_<E>.py|sh under MISSION work dir.
# Flow: vramwait -> preflight -> begin -> gpu_worker -> complete.
set -u
E=$1; TMO=${2:-16}
SUP=/mnt/c/Users/Rocm/Desktop/Meng/repo/deliverables/QIR-BF16-1.2/research/memory_supervisor
W=/mnt/c/Users/Rocm/Desktop/Meng/work/qaf
EV=$HOME/qir/a7_f0/evidence
PY=$HOME/qir/bf16/venv/bin/python
mkdir -p "$EV" "$W" "$HOME/qir/a7_f0/triton_cache" "$HOME/qir/a7_f0/scratch"
[ -f "$W/spec_$E.json" ] || { echo "MISSING spec_$E.json"; exit 8; }
JOB="$W/job_$E.sh"; [ -f "$JOB" ] || JOB="$W/job_$E.py"; [ -f "$JOB" ] || { echo "MISSING job_$E.*"; exit 8; }
$PY $SUP/memory_supervisor.py vramwait --threshold 23000 --timeout 120 || { echo VRAM_NOT_RECOVERED; exit 9; }
sleep 3
# NOTE: pipeline-exit bug fixed 2026-12-12 (QIR-A7-F0): preflight FAIL must abort the run
# (original form piped into a reader that always exited 0, so `|| exit 10` never fired)
PF_OUT=$($PY $SUP/memory_supervisor.py preflight --spec "$W/spec_$E.json") || exit 10
echo "$PF_OUT" | $PY -c "import json,sys; d=json.load(sys.stdin); print('preflight pass=%s' % d['pass']); [print('  FAIL-GATE', k, v) for k, v in d['gates'].items() if str(v).startswith(('FAIL','REJECT'))]"
echo "$PF_OUT" | $PY -c "import json,sys; sys.exit(0 if json.load(sys.stdin)['pass'] else 1)" || { echo "PREFLIGHT_FAILED_ABORT"; exit 10; }
$PY $SUP/memory_supervisor.py begin --exp "$E" --spec "$W/spec_$E.json" >/dev/null
date -Is
$PY $SUP/gpu_worker.py --exp "$E" --job "$JOB" --timeout-min "$TMO" --result-out "$EV/${E}_result.json" > "$EV/${E}_worker.log" 2>&1
WRC=$?
$PY $SUP/memory_supervisor.py complete --exp "$E" --result "{\"worker_rc\": $WRC}" >/dev/null
$PY - "$EV/${E}_result.json" "$WRC" <<'EOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
    print("FINAL %s worker_rc=%s action=%s wall_s=%s vram_before=%s recovered=%s" % (
        r["exp"], sys.argv[2], r["action"], r["wall_s"], r["vram_free_before_mib"], r["vram_recovered"]))
    if sys.argv[2] != "0":
        print("--- stderr tail ---"); print((r.get("stderr_tail") or "")[-900:])
except Exception as e:
    print("FINAL worker_rc=%s (result unreadable: %s)" % (sys.argv[2], e))
EOF
exit $WRC
