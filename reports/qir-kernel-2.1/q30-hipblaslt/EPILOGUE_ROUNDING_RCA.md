# Epilogue Rounding RCA

The base Qwen-Image 2.1 DiT has **zero bias tensors** in its 265-tensor BF16
safetensors, and all 14 base Linear definitions use `bias=False`. Therefore
there is no `GEMM -> BF16 -> Bias Add -> BF16` path to compare with a fused
`GEMM -> FP32 Bias -> BF16` epilogue in the base model.

The only fused post-op is ComfyUI's `linear_input_act(self.out, self.gate_up(x),
"swiglu")`, which fuses the SwiGLU activation into the down projection. It is
not a hipBLASLt GEMM+Bias epilogue and its rounding order was not re-opened.

Verdict: **NO_OPPORTUNITY**. No rounding-boundary experiment is justified for
the base model. The FunControl/editing branch has some default-bias linears in
source, but that workflow is not physically verified and is out of Q30 scope.
