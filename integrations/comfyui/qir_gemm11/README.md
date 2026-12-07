# qir_gemm11 — opt-in ComfyUI research node

Inert unless `QIR_GEMM11=1`. Replaces only the plain ConvRot INT8 projection and
the SwiGLU down projection with the QIR XOR-LDS WMMA GEMM:

- activation quantizer remains comfy-kitchen `_rotate_quant_int8` (ConvRot G=256);
- INT8 weights, INT32 accumulation, rowwise FP32 scales, BF16 epilogue unchanged;
- verified bitwise identical to comfy-kitchen on all Qwen-Image 2.1 projection
  shapes and pixel-identical in the full DiT;
- fail-closed fallback for bias / non-BF16 / non-ConvRot / unsupported shapes.

Environment:
- `QIR_GEMM11=1` enable
- `QIR_GEMM11_LIB` shared-library path
- `QIR_GEMM11_CFG` override tile config (default shape dispatch: cfg3)
- `QIR_GEMM11_LOG` optional fallback log

Build/install: `./install.sh /path/to/ComfyUI`.
This is research code; do not enable it in Windows production by default.
