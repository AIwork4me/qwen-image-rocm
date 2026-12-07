# QIR-CLOSURE-1.1 physical harnesses

These scripts were used for the final W7900 physical validation in
`reports/qir-linux-research-1.2/`. They are research harnesses, not production
code. Paths are absolute (`/opt/work/closure/...`, `/opt/work/qir12/...`)
because the environment is a bounded lab container.

- `closure_vae.py` — guarded VAE decode with guard diagnostics and stage hashes.
- `closure_bench.py` — 10 warm-up + N synchronized-event VAE timings.
- `closure_fallback.py` — 15-case dispatch/fallback negative suite.
- `closure_compare.py` — float RGBA/stage/dispatch evidence generation.
- `closure_profile.py` — profiler summary for the final code.
- `closure_f02.py` — F02 scoreboard aggregator.
- `f03_ablation.py` — M00–M06 residency/memory ablation with sysfs sampler.
- `closure_f05.py` — bounded soak summary and profile matrix.

The upstream-level A/B/C harness and tests are in
`reports/qir-upstream-vae-1.0` evidence PR #12.
