# F04 — QIR-SAFE 1.1 No-Regression Qualification

Final PR #11 code, physical W7900. Model: Qwen-Image 2.1 turbo INT8 convrot,
8 steps, frozen conditioning `p1-zh-scene`, seeds 42 / 1337 / 20261030.
`QIR_TRACE_DIR` recorded every DiT forward tensor; traces are hashed, not
reused from the historical mission.

## Trajectory

| Resolution | Trace files per arm | Forward tensors bitwise | Final pixel exact (3 seeds) |
|---:|---:|---|---|
| 1024² | 32 | **YES, 32/32** | YES, max diff 0 |
| 2048² | 32 | **YES, 32/32** | YES, max diff 0 |

The 32 files are warm-up plus 3 seeds × 8 steps; base and safe arms align
one-to-one. No trajectory, latent, or final-pixel difference was found.

## Performance

| Res | Arm | KSampler mean (3 seeds) | Step mean | per-step improvement |
|---:|---|---:|---:|---:|
| 1024² | Base INT8 | 7.462 s | 932.5 ms | — |
| 1024² | QIR-SAFE | 7.122 s | 890.0 ms | 4.56 % |
| 2048² | Base INT8 | 41.718 s | 5213.7 ms | — |
| 2048² | QIR-SAFE | 40.649 s | 5079.9 ms | 2.57 % |

This is consistent with the historical QIR-SAFE 1.1 gain (1024 cached step
918→874 ms; 2048 ~41.4→40.2 s). No new autotuning was performed.

## Verdict

`PASS`: the final PR #11 safety work did not regress QIR-SAFE 1.1 numerics or
the already-admitted opt-in performance.

Limitation: trajectory dumps are validated by SHA-256; representative trace
files are retained locally/NFS and registered in the evidence manifest. The
full 32-file tensor dumps are not committed to Git.
