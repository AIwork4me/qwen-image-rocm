# QIR-CLOSURE-1.1 Status

**PR #11:** MERGED
- exact tested head: `791ae06f117f59f71a88559af672293b8b94f409`
- exact-head CI: SUCCESS (CPU test gate, run 47862025213)
- merge commit: `858308cf8548d06d774e5df315e7ac147f049a44`
- merge method: merge commit

**Research tag:** `qir-linux-research-1.2`
- annotated tag object: `58aee4141fede906d815de7e1f22e5432e010d8d`
- target: `858308cf8548d06d774e5df315e7ac147f049a44` (verified main commit at tag time)
- remote: verified via GitHub API

**Physical validation:** W7900 PR #11 code, 2026-12-07.
- VAE Conv2D: float/stage/RGBA/pixel bitwise exact at 1024²/1536²/2048².
- VAE performance: 44.20 % / 37.84 % / 34.12 % reduction.
- 22G/16G candidates: sampled peaks 18.51 GiB / 15.86 GiB.
- QIR-SAFE 1.1: 3-seed trajectory and pixel bitwise identical.
- Bounded 30-image soak: 0 failures.

**Declared limitations**
- Full 100×1024 + 20×2048 + 10 mixed soak not executed.
- Human quality review, 72-pair quality set, Contract C OpenVINO and
  RX 7900 XTX/RDNA4/NVIDIA physical validation remain open.
- No production default changed; research-only paths stay opt-in.
- Large raw traces are NFS-retained with SHA-256; not all tensor dumps are in Git.
