# Product blockers

1. ROCm 10.2 not installed (7.14.1 physical).
2. WSL2 absent -> no second platform.
3. Native Linux XTX qualification not executed.
4. 0/18 GEMM shapes exact-accelerated.
5. Fused attention backends non-functional on the verified stack.
6. Fused QKV rejected (exactness + 3.22 GB).
7. 2048^2/40 exceeds 22 GiB and spills 4.37 GiB.
8. Full-model per-tensor trajectory equality NOT_ESTABLISHED.
9. F0/Editing/OpenVINO TE/OCR/human review/16h stability not executed.
10. Product owner acceptance pending.
