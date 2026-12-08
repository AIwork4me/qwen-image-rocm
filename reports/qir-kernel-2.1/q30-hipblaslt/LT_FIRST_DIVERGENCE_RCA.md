# LT07 — First Divergence RCA

**NOT_RUN.** No Q30 candidate passed the microbench EXACT gate, so no Q30 full
DiT trajectory was executed and there is no Q30 first divergence to localize.

The last validated full-trajectory state is QIR2.1:
- full 24-step trajectory: PASS;
- 40-step: PASS at 1024² and 1920×1088 only;
- VAE float output: PASS;
- final pixels: PASS.

The Q30 corrected harness, correct NN, fused QKV and any rocBLAS solution-index
requalification must pass microbench EXACT before a trajectory run is allowed.
