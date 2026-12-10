# X07 — BF16 24 GB Memory Pareto (Windows native, ROCm 7.14.1)

Device: RX 7900 XTX, 25,753,026,560 B = **23.98 GiB** total.
Attribution method: Windows performance counters `\GPU Process Memory(pid_*)\Dedicated Usage` and `\Shared Usage`, sampled on the ComfyUI python process (PID 17400/14600). This is **per-process device usage**, not an external DXGI total and not the torch allocator.

## Measured runs (ComfyUI 0.43.0, BF16 DiT 13.25 GB, BF16 TE 16.33 GB, BF16 VAE 0.63 GB)

| Config | Steps | Wall s | PID dedicated peak | PID shared peak | Notes |
|---|---:|---:|---:|---:|---|
| 1024² | 24 | 58.9 | 22,955.9 MiB (22.42 GiB) | 2,883.5 MiB | first of pair |
| 1024² | 24 | 60.3 | 22,956.4 MiB | 4,731.6 MiB | repeat |
| 2048² | 24 | 223.2 | 22,957.8 MiB (22.42 GiB) | 4,689.6 MiB | |
| 2048² | 40 | **355.5** | **22,962.3 MiB (22.46 GiB)** | **4,369.6 MiB** | headline requirement |
| 1920×1088 | 40 | 135.4 | NOT_ESTABLISHED (sampler window not separated) | — | runtime measured only |

Two facts follow directly:

1. **The peak is resolution-invariant** (22.42–22.46 GiB at 1024², 2048², 24 and 40 steps). The peak is therefore dominated by a load-time event (text encoder + DiT residency), not by sampling activations. Phase attribution is `NOT_ESTABLISHED` because ComfyUI does not expose per-node GPU timestamps in `/history`.
2. **The 22 GiB research target is not met.** 22.42–22.46 GiB dedicated already exceeds 22 GiB (= 22,528 MiB), and on top of it 2.9–4.7 GiB is spilled into *shared* (system) memory. The mission forbids treating that as a clean 24 GB solution.

## WDDM caveat (measured, important for future work)

`torch.cuda.mem_get_info()` returned ~25.6 GB free **during** a 13 GB model residency, and ComfyUI's `/system_stats` `vram_free` reported ~166 MB used during the same period. On this WDDM stack those APIs do **not** reflect physical residency. Only the per-process performance counters did. Any future claim based on `mem_get_info` alone is invalid here.

## Transfer microbenchmark (same device)

| Size | pinned H2D | pinned D2H | pageable H2D | pageable D2H |
|---|---:|---:|---:|---:|
| 64 MiB | 24.31 GB/s | 26.19 GB/s | 8.72 GB/s | 11.60 GB/s |
| 256 MiB | 24.28 GB/s | 26.39 GB/s | 20.67 GB/s | 22.05 GB/s |

1 GiB weight reload (pinned→device): **42.4 ms**. At 24.3 GB/s a full 13.25 GB DiT reload costs ≈ 0.55 s, which is small relative to a 355 s generation but non-trivial for a 60 s 1024² request.

## Profiles

No optimization was admitted, so all three product profiles collapse to the stock implementation:

| Profile | Definition | Measured peak | Status |
|---|---|---:|---|
| FASTEST_EXACT | stock | 22.42–22.46 GiB | only qualified option |
| BALANCED_24G | stock | same | research candidate disabled |
| LOWEST_MEMORY | stock | same | research candidate disabled |
| 22G_RESEARCH_CANDIDATE | — | — | **NOT_ACHIEVED** |

## Weight recovery / continuity

7 full-model requests were executed on one server; the DiT/TE/VAE stay resident with ComfyUI smart memory enabled. No crash and no reload failure occurred. Two runs with identical config produced **byte-identical PNGs**, so the stack is deterministic under a fixed residency contract. A run with `--disable-smart-memory` produced a different image (58.8% pixels differ, max channel delta 53), i.e. **changing the residency contract changes output** — a critical constraint for any "EXACT" quality claim.
