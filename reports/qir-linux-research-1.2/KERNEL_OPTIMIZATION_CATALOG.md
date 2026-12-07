# Kernel Optimization Catalog

| ID | Area | Implementation | Admission | Evidence |
|---|---|---|---|---|
| QIR11-GEMM | INT8 WMMA GEMM | XOR-swizzled LDS WMMA kernel (`libqirgemm.so`, `QIR_GEMM11=1`) | ADMITTED_OPT_IN | QIR-1.1; revalidated F04 |
| QIR11-FUSED | Fused QKV | QIR fusion node caches one fused QKV weight; no default change | ADMITTED_OPT_IN | QIR-1.1; revalidated F04 |
| QIR12-ATTN | High-res attention research | Tile/kernel experiments, external attention .so | RESEARCH_ONLY / not enabled | QIR-1.2 H01–H04 |
| QIR12-VAE-CONV2D | VAE singleton Conv3D→Conv2D | `qir12_lab` opt-in guard; requires `QIR12_ALLOW_UNQUALIFIED=1` | RESEARCH_ONLY (bitwise qualified) | F01/F02 |
| QIR12-MEM22G | Low-memory VAE | exclusive residency + stage-aware cache release + conv2d, fused QKV retained | ADMITTED_RESEARCH (22 GiB) | F03 |
| QIR12-MEM16G | Low-memory VAE | same without fused QKV | ADMITTED_RESEARCH (16 GiB), DiT cost declared | F03 |
| QIR-SAFE 1.1 | DiT opt-in profile | INT8 WMMA + fused QKV | ADMITTED_OPT_IN | F04 |

`QIR12_DROP_FUSED` is disabled and fail-closed. No production default was
changed by PR #11. Research-only paths remain explicit, opt-in and guarded.
