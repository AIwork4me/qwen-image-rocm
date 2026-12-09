# LT06 — 24GB Target Feasibility (Analytical, no new GPU run)

**Target:** AMD Radeon RX 7900 XTX 24GB (gfx1100). **Not physically tested.**
**Reference measurements:** W7900 48GB QIR2.1 BF16 memory Pareto (sampled peak),
not transferable as a 24GB admission.

## Weight residency

| Item | Bytes | GiB |
|---|---:|---:|
| Qwen-Image 2.1 BF16 DiT | 14,230,249,472 | 13.253 |
| VAE BF16 | 675,480,808 | 0.629 |
| QKV (32 blocks) | 3,221,225,472 | 3.000 |
| MLP gate_up (6.0) + down (3.0) | 9,663,676,416 | 9.000 |
| Attention out (32 blocks) | 1,073,741,824 | 1.000 |
| Other global/block | 271,605,760 | 0.253 |

Source: `BF16_MODEL_MEMORY.json` (safetensors header only, no tensor load).

## QIR2.1 measured peak (W7900, sampled observed peak, 20 ms)

| Resolution / steps | Combined sampled peak GiB | Fits 24 GiB? |
|---|---:|---|
| 1024×1024 / 24 | 19.835 | Yes, but tight |
| 1536×1152 / 24 | (see QIR2.1 frontier) | Yes |
| 1920×1088 / 24 | ~24.5 GB | Borderline / no margin |
| 1536×2048 / 24 | ~32.8 GiB | No |
| 2048×1536 / 24 | ~32.8 GiB | No |
| 2048×2048 / 24 | 32.881 | No |
| 2752×1536 / 24 | 32.761 | No |

QIR2.1 already declares high-resolution / 16384-token fallback. Q30 did not
change that.

## Q30 candidate impact (analytical)

| Candidate | Extra bytes if duplicated | 1024² impact | 24GB verdict |
|---|---:|---|---|
| Pre-transposed NN weights | +13.253 GiB (whole model) | far above 24 | Not feasible as duplicate |
| Fused QKV (all 32 blocks) | +3.000 GiB | 19.835 → ~22.8 GiB sampled | Tight; only with replace/lazy/CPU canonical |
| Fused MLP (all 32 blocks) | +9.000 GiB | >28 GiB | Not feasible as duplicate |
| Per-block lazy QKV | +0.094 GiB per block | amortised | Requires safe lifecycle; not built |
| hipBLASLt workspace | 0–~130 MiB observed for TN candidates | small | Acceptable if an EXACT candidate exists; none admitted |

The QKV ``duplicate`` estimate assumes both original and fused weights stay on
the GPU. The safety requirement forbids deleting the only recoverable original
weight. The viable design is CPU canonical + GPU fused copy, or a transactional
replace with rollback; neither is built or admitted.

## Missing evidence

- No new candidate workspace/peak measured (GPU queue wedge).
- No XTX physical run; no 24GB admission.
- No fused-QKV output split copy measurement.
- No full-model 24GB run with Q30 candidates.

**Verdict: `TARGET_HARDWARE_PENDING`; Q30 adds no 24GB-admitted memory cost.**
