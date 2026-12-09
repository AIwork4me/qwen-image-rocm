# QIR-GPU-REQUAL-1.0 Backlog (not completed this round)

## P0 — Harness physical qualification

1. Establish the real-shape **stock reference identity** first. The 4096³
   diagnostic showed C++ stock rocBLAS default vs ad-hoc `torch.mm` reference is
   not bitwise (39929/16777216, max_abs 0.5). Decide and document whether the
   reference is the product PyTorch path or an explicit rocBLAS stock call.
2. Run L0 CPU oracle -> L1 descriptor -> L2 small safe TN/NN -> L3 real shape.
   The first three have receipts in this closure; L3 is pending.
3. Record actual rocBLAS dispatch identity (requested vs observed) and
   hipBLASLt algorithm identity; fix any mismatch before timing.
4. Re-run the safe repeatability test and comparator negative test on the chosen
   real reference.

## P0 — 16384-token EXACT GEMM

- M=16384, N=4096, K=4096
- M=16384, N=24576, K=4096
- M=16384, N=4096, K=12288
- First verify the two existing delivered EXACT solutions, then run a bounded
  candidate competition. These shapes are not in the current table.

## P0 — 2048² controlled performance

- Re-measure A/B/C/D with controlled Worker, allocator, order, cache, clock and
  memory residency.
- Obtain an independently measured A baseline; do not use B+C−D as A.

## P1 — Existing solution optimality

- Complete per-shape enumeration for the 9 shapes without a ledger.
- Resolve the 3 delivered-ID vs ledger-fastest differences with controlled A/B.

## P1 — Corrected hipBLASLt TN/NN

- Only after the corrected harness completes physical qualification.
- Keep timing boundary explicit: kernel-only vs dispatch-inclusive.

## P1 — BF16 Fused QKV

- Baseline is three independent EXACT GEMMs.
- Account for concat/split/contiguous, workspace, weight residency, 24GB memory
  and model reload. Do not claim a gain from CPU algebra alone.

## Completion rule

No item may be marked PASS from CPU tests, mock tests or historical data. Any
real-shape failure stops the GPU worker; do not keep submitting kernels in an
unknown state.
