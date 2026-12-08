# QIR-KERNEL-2.0 — Negative and Null Results

Negative results are retained with evidence. None of these are promoted.

| ID | Hypothesis / candidate | Result | Evidence |
|---|---|---|---|
| N1 | Fastest rocBLAS solution is safe | **Rejected**: fastest is not bitwise (e.g. -1140856080 at 1.841 ms vs selected 1.875 ms at 4096³) | `evidence/GEMM_SELECTION_W7900.jsonl` |
| N2 | Historical TunableOp winner `-1140856079` is product-safe | **Rejected**: not bitwise on the real shapes; inherited 8-step trajectory gate failed in QIR-1.1 | QIR-1.1 GPU06 + this mission's ledger |
| N3 | Contiguous K/V improves the current BF16 SDPA path in-model | **NO_ESTABLISHED_GAIN_IN_MODEL**: standalone 30% attention cliff, but fresh 2752 A/B exact-only 254.672 s vs base 270.1 s; layout increment within clock drift | `evidence/LAYOUT_SCOREBOARD.csv`, `evidence/INTEGRATED_AB_SCOREBOARD.csv` |
| N4 | BF16 MLP epilogue fusion gives ≥5% MLP gain | **NO_GO_LOW_ROI**: SwiGLU elementwise is ~0.9% of step; gate/up already fused | `Q06_MLP_FUSION_VERDICT.md` |
| N5 | KV cache re-engineering is needed | **NO_GO_NO_BOTTLENECK**: native exact prefix cache; `aten::cat` <1% | `Q07_KV_CACHE_RESIDENCY_VERDICT.md` |
| N6 | HIP Graph / torch.compile adds ≥2% on the BF16 path | **Not admitted**: prior GPU-busy 98.9%, Amdahl ceiling <1%; no new physical test | QIR-1.1 GPU08 (historical, not re-run) |
| N7 | F0 Triton autotune can be qualified in this environment | **BLOCKED_DEPENDENCY**: flash_attn/AITER not installed; product F0 source inaccessible | `configs/flash_attention_tuned.json` |
| N8 | Native editing F0 can be safely enabled by deleting the ref_latents guard | **Not attempted / rejected as unsafe**: guard semantics cannot be reviewed without product source | `PRODUCT_OWNER_REQUIRED_INPUTS.md`, `Q04_EDITING_ATTENTION_RCA.md` |
| N9 | W7900 48GB can proxy RX 7900 XTX 24GB | **Rejected**: 2752×1536 sampled peak 33.5GB; target is 24GB | `HARDWARE_IDENTITY.json` |
| N10 | 40-step high-resolution performance can be extrapolated from 24 steps | **Rejected as evidence**: not measured; left null | this report |
| N11 | EXACT GEMM gives ≥10% at 2752×1536 | **Not established**: measured 6.09% (attention dilution); still PASS ≥5% | `evidence/PERFORMANCE_SCOREBOARD.csv` |
| N12 | PNG file SHA can be used as quality evidence | **Falsified**: four identical-pixel baseline PNGs had different file hashes | `BASELINE_DETERMINISM_REPORT.md` |
