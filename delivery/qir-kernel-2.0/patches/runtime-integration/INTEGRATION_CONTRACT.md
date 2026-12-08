# Runtime integration contract (no physical patch available)

`workers/comfy_nodes/qwen_f0.py` at Runtime `74b9cb36` was not accessible to
this mission (`Repository not found`). No file-level patch is claimed.

## Required hook point

In the product process, after the DiT model is constructed and **before the
first sampling step**:

```python
import sys

sys.path.insert(0, "/opt/qir-kernel-2.0")
from src.gemm_dispatch import enable_exact_gemm

st = enable_exact_gemm()  # QIR20_EXACT_GEMM=auto by default
if not st.enabled:
    log.warning("QIR20 exact GEMM disabled: %s", st.reason)
```

Optional Qwen-Image 2.1 high-resolution layout (q>=15000):

```python
from src.attention_layout import enable_attention_layout

st2 = enable_attention_layout()  # QIR20_ATTN_LAYOUT_CONTIG=auto
```

## Hard requirements

1. Keep the original F0 attention/editing path; do not replace it.
2. Do not enable TunableOp search on customer devices.
3. Do not copy the W7900 CSV to RX 7900 XTX or another stack.
4. Log `st.to_dict()` once per process.
5. If any check fails, continue with the stock path.

## What remains for Mr. Meng

- Provide `qwen_f0.py` (or a redacted call graph) so the hook can be placed in
  the real model-load path.
- Provide the real F0 baseline for an A/B; the current percentages are relative
  to the reconstructed SDPA baseline.
- Confirm whether F0 bypasses `comfy.ops.scaled_dot_product_attention`; if so,
  the layout adapter must be re-targeted or disabled.
