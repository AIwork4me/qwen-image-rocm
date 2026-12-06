# MISSION QIR-KERNEL-1.0 — execution record

- Objective: find and verify a numerically safe RDNA3 (gfx1100) DiT kernel/operator
  optimization for Qwen-Image 2.1 under a frozen generation contract, and produce a
  Linux RX 7900 XTX 24 GB portability plan.
- Primary hardware: physical AMD gfx1100 48 GB (W7900 class), ROCm 7.2.4 userspace
  / torch 2.10.0+rocm7.2.4, ComfyUI 0.43.0 pinned b5a4321.
- Stacked base: PR #8 head 538aca6e... (PR not merged); main acc318fc....
- Phases: K00 baseline/contract, K01 profiling, K02 fused QKV, K03 GEMM research,
  K04 attention/block fusion, K05 numerical/quality, K06 integration/portability/delivery.
- Governing rules: real hardware only; no fabricated human review; negative results
  retained; admission gate pre-registered (Tier S/N/R + >=2% DiT); historical and fresh
  results separated; weights not committed.
- Deliverable: branch mission/qir-kernel-1.0-rdna3-dit-acceleration on
  https://github.com/AIwork4me/qwen-image-rocm + Draft PR, evidence and reports.
