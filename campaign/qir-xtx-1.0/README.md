# MISSION QIR-XTX-1.0 — Campaign Ledger (Windows-native track, ROCm 7.14.1)

Mission ID: **QIR-XTX-1.0**
Base commit: `ddaf4b7c8332038a69f182f922b1d704f9202b7b` (remote `main` at mission start, 2026-12-10)
Branch: `mission/qir-xtx-1.0-dual-track-rocm102`
Hardware: AMD Radeon RX 7900 XTX (PCI `1002:744c`, gfx1100, 25,753,026,560 B VRAM = 23.98 GiB)

## Scope deviation — read this first

The mission contract freezes **ROCm 10.2** as the research stack on **two equal tracks (Windows native + WSL2)**.
Neither precondition is true on this host, and this was measured, not assumed:

| Requirement | Actual state | Evidence |
|---|---|---|
| ROCm 10.2 | **ROCm 7.14.1** (HIP 7.14.60850, rocBLAS 5.5.0, MIOpen 3.5.2, torch 2.12.0+rocm7.14.1) | `windows_native/X00/ROCM102_LIBRARY_IDENTITY.json` |
| WSL2 track | **WSL not installed** (`wsl --status` exit 50, no Lxss registry key) | `wsl2/X00/WSL2_TRACK_BLOCKER.json` |
| Native Linux target | **No Linux host available** | this file |

Consequences, enforced throughout:

* No result here is labelled `ROCM102`. Every record carries `rocm=7.14.1`.
* The WSL2 track contributes **zero executed slots**. It is `BLOCKED_NOT_INSTALLED`, never counted as run.
* The 36-slot objective is therefore reported as **18 Windows slots + 18 WSL2 slots NOT_EXECUTED**; the 36-slot coverage is **50% by design of the environment**, not by choice.
* No Native-vs-WSL2 performance or numerical comparison is claimed. `COMMON_KERNEL_IDENTITY_NOT_ESTABLISHED` and no RCA is fabricated.
* Linux delivery assets are **research candidates**; the product gate remains `PRODUCT_ADMISSION_NOT_ESTABLISHED`.

## What this campaign does establish (real, on the physical GPU)

* X00 environment identity and 18-item capability matrix on ROCm 7.14.1 / gfx1100.
* X03 18-shape BF16 GEMM qualification: stock (hipBLASLt), pre-transposed NN layout, repeatability, byte comparison, CPU FP64 oracle.
* X04 attention backend reality: ComfyUI's Qwen-Image default path is **not** SDPA; fused SDPA backends raise `hipErrorInvalidValue` on this build; math works.
* X06 operator-level Conv3d→Conv2d equivalence on the real Wan2.2 VAE weights (kernel 1×3×3, T=1).
* X07 full-model BF16 memory and latency at 1024² and 2048² with per-process dedicated/shared VRAM sampled from Windows GPU performance counters.
* X08 fused-QKV operator qualification against three independently qualified GEMMs, using real DiT weights.

## Directory layout

```
campaign/qir-xtx-1.0/
  windows_native/X00..X09   real evidence (jsonl/csv/json/md)
  wsl2/X00                  BLOCKED evidence only
  cross_platform/           blocked-by-environment statement (no fabricated comparison)
```

Every JSONL record carries: `experiment_id`, `platform`, `source_commit`, `environment`, `baseline`, `candidate`, hashes, `actual_dispatch` where observed, `numerical_result`, `timing_result`, `memory_result`, `failure_reason`, `admission_status`, `evidence_paths`.

## Claim discipline

* `EXACT` means **raw-byte equality** of the bf16 output tensor (SHA-256 over bytes), not "close enough".
* A faster candidate that is not byte-identical is `NOT_ADMITTED_EXACT`.
* Timing is GPU-event based, 10 warmup / 30 timed, three alternating batches; no profiler in timed runs.
* Missing measurements are reported as `NOT_ESTABLISHED`, never as zero.
