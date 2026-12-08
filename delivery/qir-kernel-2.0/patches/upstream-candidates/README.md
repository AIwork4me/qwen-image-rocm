# Upstream candidates (not submitted)

The following are evidence-backed but **not** submitted in this mission; product
delivery has priority.

1. **rocBLAS heuristic regression / explicit solution table**
   - On gfx1100 BF16 TN shapes, the stock heuristic is 10–29% slower than the
     fastest bitwise-identical explicit solution.
   - Minimal reproducer: `benchmarks/select_exact_solutions.py`.
   - Upstream value: a quality-constrained solution-selection helper or
     documentation for PyTorch TunableOp bitwise survival checks.
2. **SDPA K/V layout cliff at 16512 tokens**
   - Standalone AOTriton flash: strided 331.8 ms -> contiguous 231.4 ms
     (copy included), bitwise output.
   - In-model gain is only ~2% on this DiT; report as a kernel-level observation,
     not a product claim.
3. **ComfyUI Qwen-Image 2.1 layout**
   - The model already avoids transposes; the remaining strided SDPA input is
     upstream `attention_pytorch`. A native `skip_reshape/contiguous-KV` option
     could be proposed with the above evidence.
4. **Numerical regression tests**
   - `tests/test_gemm_numerics.py` is a ready-made checker for TunableOp
     solution changes.

No upstream PR was opened; no claim of acceptance.
