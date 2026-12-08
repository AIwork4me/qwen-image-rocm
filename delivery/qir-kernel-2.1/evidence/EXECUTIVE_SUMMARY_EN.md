# QIR-KERNEL-2.1 Executive Summary (EN)

Status: W7900 reference research and transfer package qualified; product
admission is **not** established.

- Exact BF16 GEMM: 15 real shapes, bitwise on random and real activations.
- Singleton Conv3D→Conv2D VAE: full float, 6 decoder stages, RGBA/alpha bitwise.
- Composition: 8 mandatory resolutions, A/B/C/D, pixels and latents exact.
- 1024²/24 combined wall reduction: 16.434%.
- Runtime TunableOp is process-wide; activation is transactional and requires
  a dedicated worker; unknown shapes stay stock.
- Install/health/reproduce/rollback tested on a real isolated ComfyUI tree.
- Blockers: F0 product baseline, physical RX 7900 XTX, human review, 16h long
  window, OCR engine, editing workflow, 16384-token exact GEMM shape.
