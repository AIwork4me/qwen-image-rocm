# Radeon GPU Kernel Lab v2 — Design (QIR-KERNEL-1.2)

Reuse-first extension of `bench/qir_kernel_lab/` (v1: GEMM L0–L2, mutation gate,
paired A/B, soak). v2 adds attention and VAE adapters plus independent evidence
recompute. No parallel script universe: every entry below is a real, executed
CLI (see `docs/qir-kernel-1.2/REPRODUCE.md` for the verified commands).

## Components

| Component | File | Purpose |
|---|---|---|
| Attention harness | `bench/qir_kernel_lab/attn12_bench.py` | real dumped Q/K/V, `full`/`quant`/`attend` CUDA-event timing, repeat stability, FP32 sampled reference, bitwise vs baseline |
| Attention dump | `integrations/comfyui/qir12_lab` (`QIR12_ATTN_*`) | capture the exact bf16 tensors and per-call GPU time of every attention call per DiT forward, with true shapes/paths/mask flags |
| Attention trace analysis | `bench/qir_kernel_lab/h01_analyze.py` | shape inventory, per-step totals, roofline (effective TOPS) |
| VAE harness | `integrations/comfyui/qir12_lab` (`QIRVAEDecode`) | production VAE path with residency control, tiling, CUDA-event decode time, 20 ms sysfs **device** VRAM peak (resolved via rocm-smi BDF), allocator peaks, optional op table |
| VAE matrix | `bench/qir_kernel_lab/vae12_matrix.py` | many decode configs in one warm server, PNG pixel hash per config |
| Paired runner | `bench/qir_kernel_lab/run_ab.py` (v1) | Contract-A/B paired A/B, frozen conditioning, per-step times, device VRAM peak |
| Single-pass runner | `bench/qir_kernel_lab/run12.py` | Contract-A/B single arm, frozen latent save/load, DiT→VAE or VAE-only |
| Mutation | `lab.py` (v1) + attention/VAE mutants (H08) | wrong scale/mask/tile/halo/crop/offset must be detected |
| Recompute | `bench/qir_kernel_lab/recompute12.py` | rebuild scoreboards from raw records, not summaries |

## Six-level qualification (applied per candidate)

* **L0 capability** — gfx1100, ROCm 7.2.4 userspace / 7.1.3 driver, torch
  2.10.0+rocm7.2.4, comfy-kitchen 0.2.40; attention needs `int8_attention_is_available`.
* **L1 numerical** — real tensors; candidate vs QIR-SAFE-1.1 kernel bitwise on
  all heads; independent chunked-FP32 reference on sampled heads; mutation gate.
* **L2 microbench** — warmed 30-iteration median/p95/CV, independent process,
  50-rep repeat stability.
* **L3 component** — attention across blocks/steps at real shapes; VAE decoder
  stage timing and peak bytes.
* **L4 model stage** — full 8-step DiT (INT8) / 40-step BF16; full VAE decode.
* **L5 application** — Contract B pipeline, Contract V, exact PNG bytes,
  frozen-conditioning 3-seed paired set, stability soak.

## Measurement contracts

* A DiT-only: frozen conditioning, noise, sigmas, sampler, scheduler.
* V: VAE-only on frozen latents, no DiT resident.
* B: conditioning-ready → PNG bytes; report compute sum, server wall, client wall.
* C: fresh CPU OpenVINO TE → GPU; **NOT_ESTABLISHED** without OpenVINO.

## GPU serialization

One GPU workload at a time. `campaign/qir-kernel-1.2/GPU_LEASE_LEDGER.jsonl`
records every acquisition/release. CPU compilation and report writing may run
in parallel; no second ComfyUI/benchmark process may touch the device.

## Evidence discipline

* Raw first: every scoreboard is derivable from JSON/JSONL/PNG bytes in
  `bench/results/qir-kernel-1.2/`, `bench_results/` or `/opt/work/qir12/artifacts`.
* No NaN/Infinity in JSON; unavailable => `null` + status.
* Errata never overwrite history; corrections are new files.
