# LT06 — Weight Residency Report

- Base BF16 DiT: 13.253 GiB (265 tensors). VAE: 0.629 GiB.
- Per transformer block: 416 MiB (QKV 96, attn_out 32, gate_up 192, down 96).
- QKV all blocks: 3.0 GiB; MLP all blocks: 9.0 GiB.
- QIR2.1 1024²/24 sampled peak: 19.835 GiB (fits 24GB, tight).
- 2048²/24 and 2752×1536/24 sampled peaks: ~32.8 GiB (do not fit 24GB).

## Q30 candidate residency

- Pre-transposed NN weights: duplicate would add 13.253 GiB; replace/lazy/CPU
  canonical required. No lifecycle adapter is built.
- Fused QKV duplicate: +3.0 GiB; 1024² would be ~22.8 GiB sampled, leaving little
  margin; not admitted.
- Fused MLP duplicate: +9.0 GiB; not feasible on 24GB.
- Workspace: rocBLAS Tensile workspace not exposed per solution; hipBLASLt
  observed up to 136,323,072 bytes for some TN candidates; no exact candidate.

**No new weight layout enters the product path.** The QIR2.1 delivery remains
unchanged. RX 7900 XTX 24GB is still `TARGET_HARDWARE_PENDING`.
