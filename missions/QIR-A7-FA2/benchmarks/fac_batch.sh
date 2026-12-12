#!/usr/bin/env bash
# Batch driver: create specs + run a series of supervised experiments serially.
#   usage: fac_batch.sh <series> [procs]
# series: trackP(5) trackT(5) block(5)
set -u
RUN=/mnt/c/Users/Rocm/Desktop/Meng/repo/missions/QIR-A7-FA2/benchmarks/run_fac.sh
mk() { # mk E fixture stage pred_mib wall
python3 - "$@" <<'EOF'
import json, sys
e, fixture, stage, pm, wall = sys.argv[1:6]
pm = json.loads(pm)
spec = {"exp_id": e, "stage": stage, "fixture": fixture,
        "kernel_variant": "all qualified backends (see fixture)",
        "predicted_device_mib": {"input": pm[0], "output": pm[1], "reference": pm[2], "temp": pm[3], "workspace": pm[4], "runtime": 640},
        "predicted_host_gib": 1.5,
        "attention": {"involved": True, "backend": "a7 T4/T7 + fa05 + fa02", "materializes_score_matrix": False, "tile_bound_mib": 512},
        "vae_decode": False, "expected_wall_min": wall}
open(f"/mnt/c/Users/Rocm/Desktop/Meng/work/fac/spec_{e}.json", "w").write(json.dumps(spec, indent=1))
EOF
}
S=${1:?series}
N=${2:-5}
case $S in
  trackP)
    for i in $(seq 1 $N); do
      E=$(printf "E%04d" $((44 + i))); P=$i
      mk $E "QIR-A7-FA2 Track P stat proc $P/$N: interleaved operator competition strict/perf/fa05/fa02, 4 workpoints, 10w+30t" research-8g "[1400,700,0,1400,512]" 10
      FAC_EXP=$E FAC_PROC=$P bash $RUN $E 16 || exit $?
    done ;;
  trackT)
    for i in $(seq 1 $N); do
      E=$(printf "E%04d" $((49 + i))); P=$i
      mk $E "QIR-A7-FA2 Track T stat proc $P/$N: FA02 official autotune ON, same protocol" research-8g "[1400,700,0,1400,512]" 18
      FAC_EXP=$E FAC_PROC=$P FAC_T=1 bash $RUN $E 22 || exit $?
    done ;;
  block)
    for i in $(seq 1 $N); do
      E=$(printf "E%04d" $((54 + i))); P=$i
      mk $E "QIR-A7-FA2 block stat proc $P/$N: real block-0 weights replay, backends strict/perf/fa05/fa02" research-8g "[900,500,0,1200,512]" 14
      FAC_EXP=$E FAC_PROC=$P bash $RUN $E 18 || exit $?
    done ;;
  *) echo "unknown series $S"; exit 2 ;;
esac
echo "SERIES $S DONE"
