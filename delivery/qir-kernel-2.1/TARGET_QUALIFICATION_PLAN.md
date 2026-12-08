# RX 7900 XTX 24GB Target Qualification Plan

Status: `TARGET_HARDWARE_PENDING`.

1. Identity: PCI BDF, Device/Subsystem ID, VBIOS, 24GB VRAM, driver/userspace.
2. Runtime: confirm PyTorch/HIP/rocBLAS/hipBLASLt/gfx1100 match a new profile.
3. Reject the W7900 CSV by the VRAM/SKU guard (must not activate).
4. Enumerate rocBLAS solutions for the 15 real shapes on the XTX, run each on
   the same real tensors, keep only `torch.equal` solutions, benchmark, build a
   new CSV, hash and validator profile.
5. Re-run operator, 24/24, 40/40, VAE float/RGBA, pixels, 24GB memory and a
   mixed queue.
6. Only then create `QIR21-EXACT-GEMM-RX7900XTX-LINUX-V1`.

The one-time flow is scripted in `scripts/qualify_rx7900xtx_linux.sh`; normal
product use requires no autotune.
