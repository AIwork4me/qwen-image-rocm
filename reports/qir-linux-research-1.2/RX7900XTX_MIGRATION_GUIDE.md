# RX 7900 XTX / RDNA3 Migration Notes (not physically validated here)

The W7900 validation does not transfer automatically to RX 7900 XTX. The
following must be re-run on the target card before any admission claim:

1. Freeze the exact GPU identity (PCI ID, board, VRAM, gfx, ROCm, torch).
2. Re-run F01 dispatch and fallback tests; verify the guard does not fall back
   spuriously.
3. Re-run F02 1024²/1536²/2048² A/B with a minimum of 30 paired measurements.
4. Re-run F03 memory profiles because 24 GB changes the 22G/16G budgets.
5. Re-run F04 INT8 trajectory bitwise checks at 3 seeds.
6. Re-check QIR-SAFE 1.1 GEMM kernel compatibility (XOR LDS WMMA).
7. Do not inherit W7900 performance or memory numbers.

Historical migration guidance remains in
`reports/qir-kernel-1.2/RX7900XTX_LINUX_MIGRATION_GUIDE.md` as context only.
