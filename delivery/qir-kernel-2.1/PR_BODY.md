## QIR-KERNEL-2.1 — Linux Quality-Preserving Acceleration Delivery

Adds the standalone delivery package for the W7900 reference baseline:

- fail-closed exact BF16 GEMM dispatch (default OFF, no autotune);
- guarded singleton Conv3D→Conv2D VAE adapter (default OFF);
- four-layer runtime guard + transactional activation + fresh-worker rollback;
- one-command install, JSON health check, reproduction and rollback scripts;
- A/B/C/D benchmark harness, W7900 qualification script and RX 7900 XTX
  target-qualification script (no W7900 table transfer);
- F0 integration contract and target qualification plan.

### Product gate

```
W7900 reference qualification: PASS
F0 product baseline:           F0_PRODUCT_BASELINE_PENDING
RX 7900 XTX 24GB:              TARGET_HARDWARE_PENDING
Human review / 16h window:     PENDING
Product admission:             PRODUCT_ADMISSION_NOT_ESTABLISHED
Production default changed:    NO
```

### Safe operation

- Enable only in a dedicated worker: `QIR21_EXACT_GEMM=on`, `QIR21_VAE_CONV2D=on`.
- Unknown GEMM shapes stay on stock PyTorch.
- Any guard/load/self-test failure disables TunableOp and marks the worker
  TAINTED; guaranteed stock recovery is a new worker.
- Install and enable are separate; rollback removes only this package's link.
