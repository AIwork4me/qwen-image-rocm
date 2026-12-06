# K04 — Attention & DiT Block Operator Fusion

## 1. Attention backend qualification (real gfx1100)

Measured on the 1024² cached-step shapes (heads=32, head_dim=128,
image q_len=4096, joint k_len=4148, text q/k=52):

| Backend | Path | Image segment | TFLOPS | Tier |
|---|---|---|---:|---|
| PyTorch SDPA (AOTriton flash) | `attn_fwd` | 13.89 ms/block | 20.2 | reference |
| Comfy Kitchen int8 | `int8_attn_kernel` + q/k/v quant | 3.76 ms/block | 74.0 | R when forced on block 0 |
| Comfy Kitchen sol_attn | sparse | not applicable (q_len ≠ k_len) | — | NOT_RUN |

The checkpoint itself embeds `comfy_attention.config` in blocks 1–31 selecting
`comfy_kitchen_int8`. Block 0 has no config and uses flash. `--use-ck-attention`
changes only block 0, which is why the historical INT8 "CK vs default" result
was flat. Measured this round: 7.400 → 7.322 s DiT (+1.02%); fixed-conditioning
trajectory diverges beyond the Tier-N threshold (final latent max |Δ|=1.09,
cosine 0.9967), so it is **Tier R** and not admitted.

## 2. QK Norm + RoPE / layout

- 2.1 uses `(B,N,H,D)` throughout and a RoPE table laid out for the fused
  `ck.rms_rope` kernel; there are **no** transposes in the attention path.
- `ck.rms_rope` is already fused (RMSNorm + RoPE for Q and K) and costs
  9.39 ms/step (1.0%).
- Fusing it into the QKV GEMM epilogue or into the attention INT8 quantizer is
  a valid future fusion, but the measured ceiling (≤0.7–2.7% step) and the risk
  of changing the quantized-attention numerics did not justify an unverified
  production change in this campaign. Recorded NOT_RUN with the ceiling.

## 3. AdaLN / residual / MLP

- All 32 blocks share one modulation (`model.modulation`); AdaLN is fused
  (`ck.adaln`, 18.1 ms/step), gated residual uses `addcmul_` (7.5 ms/step).
- MLP gate/up is one GEMM and the SiLU gate is folded into the down
  projection's input quantizer (`linear_input_act(..., "swiglu")`).
- No additional MLP fusion with a ≥2% ceiling was found.

## 4. HIP Graph / torch.compile (bounded)

The measured GPU is 98.9% busy (INT8) / 99.5% (BF16); non-kernel wall time is
~1%. Even perfect host-side elimination cannot pass the 2% admission gate.
A bounded torch.compile run was therefore **NOT_RUN with evidence**, not
skipped silently. No graph capture was used in any benchmark.

## 5. Negative results

See `NEGATIVE_RESULTS.md`. Key: forcing CK attention is faster but fails
numerics; prefix-KV cat removal is ~1% and would require a split-KV attention
kernel; QK-norm+RoPE fusion is ~0.7%; output-projection fusion needs a custom
attention+GEMM kernel. None reaches the pre-registered admission bar with a
Tier-S proof.

## 6. Numerical propagation (fixed conditioning)

| Candidate | Step 0 max |Δ| | Final step max |Δ| | Final cosine | Verdict |
|---|---|---:|---:|---:|---|
| Fused QKV (INT8/BF16) | 0 | 0 | 1.0 | Tier S |
| Forced CK (all blocks) | 0.195 | 1.090 | 0.99667 | Tier R |

The divergence in the CK path is a real algorithmic change (INT8 attention
quantization), not measurement noise; it also exceeds the baseline's own
cross-process TE noise in the latent space.
