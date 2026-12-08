# Q03 — F0 FlashAttention Offline Autotuning Verdict

**Verdict: `BLOCKED_DEPENDENCY` — no F0 autotune result is claimed.**

## 1. What the mission asked to freeze

Historical product configuration:

```bash
AITER_TRITON_ONLY=1
FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=FALSE
```

The product source (`workers/comfy_nodes/qwen_f0.py`) and the exact F0 build
were not accessible. In the mission environment:

* `import flash_attn` → `ModuleNotFoundError`;
* no AITER installation;
* the accessible ComfyUI 0.43.0 path logs `Using pytorch attention` and routes
  full attention through PyTorch SDPA (AOTriton flash → efficient → math).

The ROCm flash-attention source was inspected. Its Triton backend installs
`third_party/aiter` and can replace the frozen Triton; doing that inside the
frozen baseline window would invalidate the environment. No product F0
autotune was run, and `configs/flash_attention_tuned.json` is shipped with
`status=BLOCKED_DEPENDENCY` and zero shape entries.

## 2. What was measured instead (not an F0 autotune claim)

The attention/layout microbenchmark measures, on the real target shapes:

* ComfyUI-like SDPA priority (flash first);
* explicit FLASH_ATTENTION, EFFICIENT_ATTENTION, MATH where available;
* original `(B,N,H,D)` strided layout vs contiguous `(B,H,N,D)` K/V.

See `evidence/ATTENTION_MICROBENCH.jsonl` and
`evidence/LAYOUT_SCOREBOARD.csv`. Any performance difference here is a
baseline-attention observation, not an F0 tuned result.

## 3. What must happen on the product machine

1. Freeze the real F0/AITER/Triton source and environment variables.
2. Record the current default kernel configuration and real Q/K/V shapes.
3. Run `FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=TRUE` **offline** for the real
   shapes (including multiple reference editing shapes).
4. Qualify BF16 QK/softmax/PV, masks, odd lengths, non-contiguous inputs.
5. Ship a per-shape JSON and a deterministic dispatch with fallback to F0.
6. Never autotune on a customer device.

Until then: `NO_ESTABLISHED_GAIN`, not a negative result and not a PASS.
