# qir_kernel_lab — gfx1100 GPU kernel qualification framework (v1)

Long-lived Radeon research platform used by QIR-KERNEL-1.1. It is designed to be
reused for YuE2 GEMV, other DiTs and other gfx1100 / RDNA parts with re-tuning.

## Modules

| File | Purpose |
|---|---|
| `lab.py` | L0 capability, L1 independent integer reference, L2 benchmark, mutation configs |
| `cli.py` | one-command capability / bench-gemm / autotune / numerical / ab / matrix / soak / recompute / resume / build |
| `run_ab.py` | Contract-B paired A/B (fresh server, frozen cond, step/VRAM/image records) |
| `matrix.py` | resolution matrix in one warm server |
| `soak11.py` | stability soak with prompt/seed/resolution variation and VRAM timeline |
| `ledger.py` | append-only experiment/candidate/execution/negative/RCA ledgers |

## Rule

A kernel is ranked only after it passes the independent integer reference, the
full-tensor bitwise check, repeated stability, and the mutation gate. Wrong but
fast candidates never enter the ranking. All search records are kept.

## Status

The framework is usable for other GEMM models now. GEMV / attention need their own
`lab` policy modules (not written in this mission). RDNA architectures other than
gfx1100 require a new L0 + L1 + L2 qualification; no silent reuse of W7900 tuning.
