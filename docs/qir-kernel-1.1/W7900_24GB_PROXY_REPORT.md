# W7900 24 GiB Proxy Report

**This is a logical/actual-device-budget experiment on a 48 GiB W7900. It is NOT
an RX 7900 XTX physical qualification.**

| Case | Peak (device) | ≤22 GiB | Cost |
|---|---:|---|---|
| 1024² INT8 (no TE) | 13.59 GB | YES | none |
| 2048² INT8 untiled VAE | 26.5–27.3 GB | NO | — |
| 2048² + tiled VAE 1536/128 | 21.70 GB | YES (narrow) | +8.1 s |
| 2048² + tiled VAE 1024/128 | 13.26 GB | YES | +10.9 s |
| 2048² + tiled VAE 512/64 | 9.81 GB | YES | +21.3 s |
| 2048² BF16 + tiled VAE1536 | 27.9 GB | NO | — |

The 22 GiB goal is met for 2048² only with tiled VAE. The 1536 tile leaves only
~2.3 GiB under a 24 GiB card before OS/driver/other allocations; the 1024 tile
(13.26 GB) is the safer XTX candidate. A real 24 GiB card also has less usable
VRAM than 24.0 GiB, so physical validation is mandatory.
