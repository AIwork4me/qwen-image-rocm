#!/usr/bin/env bash
# FAC27 — supervisor fault-injection regression (CPU-only; no GPU workloads).
# T1: over-budget spec must fail preflight and abort the runner BEFORE the job.
# T2: tripped breaker must block; authorized reset must restore.
# T3: stale gpu_worker.lock (dead PID) must not be judged healthy-running.
# Cites (no rerun needed): E0038 rc=11 (failed job recorded non-success,
# exit code propagated through run_fac.sh -> shell).
set -uo pipefail
export HSA_ENABLE_DXG_DETECTION=1
export ROCPROFILER_REGISTER_ENABLED=0
SUP=/mnt/c/Users/Rocm/Desktop/Meng/repo/deliverables/QIR-BF16-1.2/research/memory_supervisor
PY=$HOME/qir/bf16/venv/bin/python
W=/mnt/c/Users/Rocm/Desktop/Meng/work/fac
EV=$HOME/qir/a7_fa2/evidence
R="$HOME/qir/a7_fa2/evidence/FAC27_supervisor_tests.txt"
{
echo "=== FAC27 supervisor fault-injection $(date -Is) ==="

echo "--- T1: over-budget preflight abort ---"
cat > "$W/spec_FAC27T1.json" <<'EOF'
{
 "exp_id": "FAC27T1",
 "stage": "research-4g",
 "fixture": "FAC27 fault injection: absurd 40000MiB prediction must FAIL preflight",
 "kernel_variant": "none (must not run)",
 "predicted_device_mib": {"input": 39000, "output": 500, "reference": 100, "temp": 100, "workspace": 100, "runtime": 640},
 "predicted_host_gib": 0.5,
 "attention": {"involved": false, "backend": "none", "materializes_score_matrix": false, "tile_bound_mib": 0},
 "vae_decode": false,
 "expected_wall_min": 1
}
EOF
echo "echo SHOULD_NOT_RUN" > "$W/job_FAC27T1.sh"
bash /mnt/c/Users/Rocm/Desktop/Meng/repo/missions/QIR-A7-FA2/benchmarks/run_fac.sh FAC27T1 3
echo "T1 run_fac rc=$? (expect 10)"
[ ! -f "$EV/FAC27T1_result.json" ] && echo "T1 PASS: no worker result created" || echo "T1 FAIL: worker ran!"

echo "--- T2: breaker trip blocks, authorized reset restores ---"
$PY $SUP/memory_supervisor.py breaker --trip "FAC27 fault-injection test (no real fault)"
$PY $SUP/memory_supervisor.py breaker --status
$PY $SUP/memory_supervisor.py preflight --spec "$W/spec_FAC27T1.json" >/dev/null 2>&1
echo "T2a preflight-under-trip rc=$?"
bash /mnt/c/Users/Rocm/Desktop/Meng/repo/missions/QIR-A7-FA2/benchmarks/run_fac.sh FAC27T1 3
echo "T2b run_fac-under-trip rc=$? (expect nonzero, no SHOULD_NOT_RUN above)"
$PY $SUP/memory_supervisor.py breaker --reset --authorize "FAC27 fault-injection test complete"
$PY $SUP/memory_supervisor.py breaker --status

echo "--- T3: stale lock (dead pid) ---"
# craft a stale lock then run a trivial CPU job through gpu_worker
LOCK=$HOME/qir/bf16_12/ledger/gpu_worker.lock
if [ -f "$LOCK" ]; then cp "$LOCK" "$LOCK.fac27bak"; fi
printf '{"pid": 999999, "exp": "STALE_TEST", "ts": "2026-12-01T00:00:00"}' > "$LOCK"
cat > "$W/spec_FAC27T3.json" <<'EOF'
{
 "exp_id": "FAC27T3",
 "stage": "research-4g",
 "fixture": "FAC27 fault injection: stale lock must not block a new CPU-only job",
 "kernel_variant": "cpu echo job",
 "predicted_device_mib": {"input": 10, "output": 10, "reference": 0, "temp": 10, "workspace": 10, "runtime": 100},
 "predicted_host_gib": 0.2,
 "attention": {"involved": false, "backend": "none", "materializes_score_matrix": false, "tile_bound_mib": 0},
 "vae_decode": false,
 "expected_wall_min": 1
}
EOF
printf '#!/usr/bin/env bash\necho CPU_JOB_OK\n' > "$W/job_FAC27T3.sh"
$PY $SUP/gpu_worker.py --exp FAC27T3 --job "$W/job_FAC27T3.sh" --timeout-min 3 --result-out "$EV/FAC27T3_result.json" 2>&1 | tail -3
WRC=${PIPESTATUS[0]}
echo "T3 gpu_worker rc=$WRC (expect 0; stale lock replaced, CPU_JOB_OK above)"
grep -o "CPU_JOB_OK" "$EV/FAC27T3_result.json" >/dev/null 2>&1 && echo "T3 PASS: job output captured" || true
[ -f "$LOCK.fac27bak" ] && mv "$LOCK.fac27bak" "$LOCK" || rm -f "$LOCK"
echo "=== FAC27 done $(date -Is) ==="
} 2>&1 | tee "$R"
