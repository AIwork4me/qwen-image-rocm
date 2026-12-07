# Stability Soak Report (QIR-KERNEL-1.1)

Candidate: QIR-SAFE Fused QKV + XOR GEMM (INT8), frozen conditioning. 2048² uses
tiled VAE 1024/overlap128. One server per resolution; varied prompts and seeds.

| Metric | Value |
|---|---|
| 1024² completed / planned | 100 / 100 |
| 2048² completed / planned | 20 / 20 |
| Failures | 0 |
| 1024² cached step median / P95 / min / max (ms) | {'median': 0.874, 'p95': 0.875, 'min': 0.87, 'max': 0.875} |
| 1024² DiT median / P95 (s) | {'median': 7.053, 'p95': 7.059, 'min': 7.033, 'max': 11.223} |
| 1024² VAE median (s) | {'median': 0.912, 'p95': 0.914} |
| 1024² device peak (MB) | 14657.9 |
| 1024² resident after first/last run (MB) | 8175.859375 / 8175.42578125 |
| VRAM drift (MB) | -0.4 |
| 2048² DiT median (s) | {'median': 40.194} |
| 2048² VAE median (s) | {'median': 14.5455} |
| 2048² device peak (MB) | 13465.2 |

Historical 1.0 30/5 soak is not reused. OOM/crash injection: NOT_RUN (not
fabricated). Recovery: fresh server per arm was exercised repeatedly; port
refusal prevents orphan attachment.
