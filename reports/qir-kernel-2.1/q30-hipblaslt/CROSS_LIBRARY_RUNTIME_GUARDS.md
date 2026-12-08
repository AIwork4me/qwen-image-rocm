# Cross-library Runtime Guards (Q30 corrected)

**Q30 adds no runtime state and no new default path.** The QIR2.1 guards remain
the product contract.

## Inherited guards

- L1 platform: Linux, gfx1100, W7900 reference VRAM, recorded PCI/VBIOS.
- L2 environment: live TunableOp validators (PT/HIP/HIPBLASLT/ROCBLAS/GCN),
  table SHA256, no forced env, no external filename.
- L3 operator: strict 4-field CSV, TN leading dimensions, explicit solutions,
  15-shape set.
- L4 state: TunableOp pristine, no pre-existing cache, dedicated worker,
  transactional activation and rollback.

## Q30-specific guard requirements (for a future admitted candidate)

1. Candidate identity: backend, solution ID/algo descriptor, kernel name,
   workspace bytes, weight layout, reference output hash.
2. Numerical identity: raw-byte stock comparison, repeat determinism, no
   non-finite surprise.
3. Weight identity: canonical source hash + transformed hash + generation ID;
   stale packed weight must be rejected.
4. Layout guard: TN/NN descriptors must pass the preflight/oracle; wrong
   transpose, wrong ld, wrong dtype, wrong QKV split must be rejected.
5. Fallback: unknown shape, unsupported workspace, hardware/software mismatch
   -> stock default; no autotune in production.
6. No process-global pollution: Q30 must not enable TunableOp or load a table
   outside the QIR2.1 transaction.

The corrected harness enforces the preflight part in
`bench/qir_kernel_21/q30/cross_library.cpp`; the product guard remains
`delivery/qir-kernel-2.1/src/gemm_dispatch.py`.
