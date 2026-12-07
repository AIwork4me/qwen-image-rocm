# QIR Linux Research 1.2 — Executive Summary

This milestone closes the QIR-KERNEL-1.0/1.1/1.2 research line on a physical
AMD Radeon PRO W7900 Dual Slot 48GB (gfx1100, ROCm 7.2.4, PyTorch 2.10.0).

**Verified on the final PR #11 code**
- QIR-SAFE 1.1 no regression: 1024² and 2048², 3 seeds each; all DiT forward
  tensors and final pixels bitwise identical.
- VAE Conv3D→Conv2D research path: 1024²/1536²/2048² full float output,
  decoder stages, RGBA alpha and pixels bitwise identical; 378/804/1360 guarded
  calls dispatch to Conv2D with zero fallbacks.
- VAE decode: 1024² 901.7→503.2 ms (−44.2 %), 1536² 1909.7→1187.1 ms
  (−37.8 %), 2048² 3662.4→2412.6 ms (−34.1 %).
- Low-memory: 22G candidate sampled pipeline peak 18.51 GiB; 16G candidate
  15.86 GiB without fused QKV. Weight recovery DiT→VAE→DiT→VAE passes.
- Upstream ComfyUI #17906: independent W7900 qualification posted; exact head
  `427eebc…`; raw VAE output bitwise identical and pixel exact. The stricter
  guard closes a CPU fallback gap without measurable W7900 cost.

**Not claimed**
Production admission, full 100/20 soak, 72-pair quality/human review, OpenVINO
Contract C, RX 7900 XTX/RDNA4/NVIDIA portability, or video/multi-frame VAE.

**Evidence**
Reports and scoreboards are in this directory and `bench/results/`; the
milestone tag `qir-linux-research-1.2` binds the final verified main commit.
