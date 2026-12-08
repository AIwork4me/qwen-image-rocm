# Cross-library Dispatch Contract (Q30 corrected)

**Status: no Q30 candidate admitted. The QIR2.1 dispatch path is unchanged.**

## Current contract

- Op signature: `GemmTunableOp_BFloat16_TN`, BF16 in/out, FP32 compute, TN
  descriptor (`lda=k`, `ldb=k`, `ldc=m`).
- Table: `delivery/qir-kernel-2.1/configs/gemm_exact_w7900_linux.csv`
  (15 entries, SHA256 `f7386f47bd2f318ff4536507d4751420d7ec9c9ac60f5c409dcb9124ae0e4afb`).
- Runtime: QIR2.1 guarded TunableOp activation; unknown shape -> stock default;
  hardware/software mismatch -> safe fallback; dedicated worker required.
- Customer: no autotune, no library choice, no weight conversion.

## Rules for a future Q30 entry

1. A candidate must be EXACT against the **stock BF16 reference** on real
   Qwen-Image 2.1 weights/activations, with repeat determinism.
2. It must be measured in a fresh controlled A/B against the QIR2.1 exact ID in
   the same environment (ABBA, 10 warmup, 30 timed, independent process).
3. It must pass workspace, peak VRAM and weight-lifecycle checks for 24GB XTX.
4. It must be expressible in the TunableOp key, or be implemented in a reviewed
   adapter. A pre-transposed NN weight or fused QKV is **not** a plain TN GEMM
   row; it cannot be disguised as one.
5. Only after full DiT trajectory/VAE/pixel admission may a delivery row change.

## Positive rocBLAS IDs

`Gemm_Rocblas_<positive>` selects hipBLASLt (one-based). On gfx1100 the rocBLAS
hipBLASLt path is not default; a future entry must document the required
runtime condition. No positive ID is admitted by Q30.
