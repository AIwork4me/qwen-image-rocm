# Open research backlog

- Re-run X05 Origami / TN-NN on a host where BF16 rocBLAS is implemented.
- Re-test fused SDPA on Native Linux ROCm 10.2; if it works, reopen X04.
- Instrument per-phase GPU timestamps in ComfyUI to separate load vs sampling peaks.
- Qualify the VAE Conv3d->Conv2d specialization across the whole decoder with RGBA/alpha hashes.
- Reduce text-encoder residency (peak is load-dominated).
- Build per-tensor trajectory hashing for full-model EXACT.
- Execute the 16h mixed-queue soak.
