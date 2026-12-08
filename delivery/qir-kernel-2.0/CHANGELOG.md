# Changelog

## 2.0.0 — 2026-12-08

### Added

- Quality-constrained rocBLAS solution selector and a 15-shape exact
  TunableOp CSV for Qwen-Image 2.1 BF16 on W7900-class gfx1100.
- Fail-closed hardware/software/validator-gated GEMM dispatcher
  (`src/gemm_dispatch.py`).
- Qwen-Image 2.1-only contiguous K/V layout adapter
  (`src/attention_layout.py`), `q_length >= 15000`, EXACT.
- HIP Event profiler and operator/kernel scoreboards.
- One-command install / health check / reproduce / qualify / rollback scripts.
- W7900 physical performance and EXACT quality evidence.
- RX 7900 XTX 24GB qualification program (`TARGET_HARDWARE_PENDING`).

### Not admitted

- F0/AITER Triton autotune (`BLOCKED_DEPENDENCY`).
- Native editing F0 (`INTEGRATION_NOT_PHYSICALLY_VERIFIED`).
- MLP epilogue fusion (`NO_GO_LOW_ROI`).
- KV cache rewrite (`NO_GO_NO_BOTTLENECK`).
- HIP Graph / torch.compile (no ≥2% Amdahl headroom).

### Known limitations

See `07_KNOWN_LIMITATIONS.md`.
