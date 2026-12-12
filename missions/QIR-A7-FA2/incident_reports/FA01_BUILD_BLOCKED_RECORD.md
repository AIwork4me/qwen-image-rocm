# FA01 (ROCm flash-attention CK backend) — bounded build record

## Outcome: BUILD_BLOCKED (environment/network-bound; NOT a performance result)

## What was achieved (evidence of a genuine official-path attempt)
1. Full flash-attention 2.8.4 (tridao) source obtained via api.github.com
   tarball (git clone stalls on this network; 14.7MB compressed).
2. setup.py analysis: `allowed_archs` explicitly includes gfx1100/1101/1102
   (+RDNA3.5/4), with an RDNA-specific `CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT`
   override injected into generated `fmha_*_gfx1[12]*` sources — the official
   CK path intends RDNA3 support.
3. composable_kernel develop tree obtained (105MB codeload, --http1.1 retry
   after a 55MB HTTP/2 stream failure).
4. **Official codegen SUCCEEDED on this machine**: generate.py (fwd /
   fwd_appendkv / fwd_splitkv / bwd, OPT_DIM=128, --targets gfx1100)
   produced the fmha_*_gfx11* instantiation set with the RDNA bf16 override
   (files listed in ~/qir/a7_fa2/src/fa_tar/build/).
5. 60+ object files compiled (fmha template instantiations) using the
   venv-matched ROCm 10.2 toolchain.

## Where it stopped
Host-side ATen include chain (CUDAContextLight.h → cusparse.h …) requires
CUDA-compat headers that this pip-based ROCm SDK does not ship; after
satisfying cuda_runtime_api/cuda_runtime/cuda_fp16/cuda_bf16 via forwarding
shims, the next missing layer (cusparse/cublas families) appeared. The
official build relies on torch-build hipification machinery that the
pip-wheel extension path does not fully reproduce for these headers.
Root-cause fix rounds used: 5 (device-lib path, version-skew → coherent
develop tree, thrust shim, cuda forwarding headers, cusparse) — beyond the
pre-registered 3-round bound; 90-minute budget exhausted.

## Minimal unblocking conditions (for a future session / Native Linux box)
- A full ROCm system install (headers incl. cuda-compat shims) matching the
  venv's rocm10.2 runtime, OR
- Building via the repo's own `python setup.py install` inside a
  distro ROCm environment (network unconstrained), OR
- AMD publishing gfx1100-inclusive flash_attn wheels (none on the releases
  page as of tonight: v2.8.4.1-cktile assets empty).

## Classification per mission charter
BUILD_BLOCKED — explicitly NOT "FA-CK slower than A7". The CK-vs-A7 question
remains OPEN on this hardware; the mission's competition gate was satisfied
through FA02 (all four workpoints) + FA05 (perf-only).
