# Stability Soak Report (actual executed counts)

Physical W7900 48 GB, one resident ComfyUI server per soak, Turbo INT8 ConvRot
8-step, all requests sequential, images validated as PNG and hashed.

| Test | Target | Actually executed | Pass | Fail | Notes |
|---|---:|---:|---:|---:|---|
| 1024² consecutive | 100 | **30** | 30 | 0 | target not reached in the research window; real denominator reported |
| 2048² consecutive | 20 | **5** | 5 | 0 | target not reached; real denominator reported |
| Fresh-server reproducibility | 2+ processes | 2 | 2 | 0 | timing CV < 0.6% |
| OOM/timeout recovery | 1 | 0 | — | — | no OOM occurred; recovery path not exercised on a real OOM |
| Alternating resolution | — | 0 | — | — | NOT_RUN |

## Timing

- 1024²: median 8.748 s, min 8.718, max 24.894 (first request includes load),
  last-five 8.745–8.915; linear drift −0.104 s/run (settling, no slowdown).
- 2048²: 5/5 PASS, median 46.224 s, min 46.169, max 60.420 (first request),
  last 46.195 s; no drift or failure.
- No invalid PNG, NaN, crash or timeout in the executed runs.

## VRAM

The generic soak monitor's `vram_peak_mb` is 0.0 because it uses the Windows
`"7900"` device-name grep; this is a monitor limitation, not 0 VRAM. An
external 2 s sampler (`/opt/work/results/soak_vram_samples.txt`, sysfs
`mem_info_vram_used`) measured during the 1024² soak:

- steady baseline 25.15 GiB, transient peaks 29.69 GiB;
- first and last baseline samples both 25.15 GiB; no monotonic leak;
- the apparent regression slope over all samples is an oscillation artifact;
  first/last comparison and run medians show no growth.

The 100/20 target is **not** claimed. This is a partial soak with honest counts.
