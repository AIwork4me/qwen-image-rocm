# Q06 — BF16 MLP Fusion Entry-Gate Verdict

**Verdict: `NO_GO_LOW_ROI` (no product kernel written).**

## 1. Source audit (accessible ComfyUI 0.43.0 Qwen-Image 2.1)

`comfy/ldm/qwen_image21/model.py`:

```python
class SwiGLUFeedForward(nn.Module):
    def __init__(..., fused=True, ...):
        self.gate_up = operations.Linear(dim, 2 * hidden_dim, bias=False, ...)
        self.out = operations.Linear(hidden_dim, dim, bias=False, ...)
    def forward(self, x):
        return comfy.ops.linear_input_act(self.out, self.gate_up(x), "swiglu")
```

* Gate and Up are already **one GEMM** (`2*hidden_dim` output).
* For BF16, `linear_input_act` takes the eager path:
  `out = self.out(_eager_input_act(x, "swiglu"))`, i.e. SiLU(gate)*up is a
  separate elementwise kernel before the Down GEMM.
* No BF16 GEMM epilogue in the product fuses SiLU/SwiGLU.

## 2. Measured cost of the unfused boundary

From the QIR-1.1 BF16 1024² profile (same stack/model, real weights) and the
QIR-2.0 attribution profile:

| component | 1024² per cached step | share |
|---|---:|---:|
| `aten::mul_` (SwiGLU multiply) | ~14.4 ms | ~0.9% |
| `aten::cat` (KV cache concat) | ~9.2 ms | ~0.6% |
| AdaLN | ~18.0 ms | ~1.2% |

The theoretical best case for a fused gate_up epilogue is removing the
elementwise multiply and one intermediate read/write, which is bounded by
~14 ms/step at 1024² (≈0.9%). A custom GEMM epilogue would also have to
reproduce the exact BF16 rounding of the gate/up outputs and the SiLU
multiply; the risk/benefit is not admissible for a <1% ceiling.

## 3. Decision

`NO_GO_LOW_ROI`:

* MLP is a real hotspot, but the *unfused boundary* is not.
* Gate/Up fusion and SwiGLU math are already present.
* Any further fusion would need a new BF16 GEMM kernel with bitwise-preserved
  rounding for a sub-1% Amdahl ceiling.
* No MLP fusion code is shipped; the entry gate was not passed.
