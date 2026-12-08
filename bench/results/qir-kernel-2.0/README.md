# QIR-KERNEL-2.0 result snapshots

These CSVs are the lightweight, GitHub-persisted scoreboards for the mission.
Raw JSONL/profiler traces and generated images are registered in
`delivery/qir-kernel-2.0/evidence/ARTIFACT_MANIFEST.json` and copied to NFS.

- PERFORMANCE_SCOREBOARD.csv — six resolutions, 24/40 steps, baseline vs exact
- QUALITY_SCOREBOARD.csv — pixel/OCR quality points
- INTEGRATED_AB_SCOREBOARD.csv — A0/A1/A2/A7 arms
- OPTIMIZATION_ABLATION_MATRIX.csv — leave-one-out at 2752x1536
- GEMM_MICROBENCH_W7900.csv — 15 isolated shape timings
- LAYOUT_SCOREBOARD.csv — standalone K/V layout cliff (research negative)
- OPERATOR_LATENCY.csv — 1024² base/exact kernel attribution
