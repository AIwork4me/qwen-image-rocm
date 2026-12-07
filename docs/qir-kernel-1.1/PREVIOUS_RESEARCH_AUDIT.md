# Previous Research Audit (QIR-KERNEL-1.0 → 1.1)

## Repository state

- main = `acc318f` (PR #7 merged). PR #8 (`538aca6e`) and PR #9 (`b0966855`) are
  still **open, unmerged**; PR #9 is stacked on PR #8.
- New branch `mission/qir-kernel-1.1-full-stack-dit-compute` is based on PR #9
  `b0966855`; the new PR is a stacked Draft against PR #9.
- No production default is changed. Historical result files are not overwritten.

## Inherited conclusions (kept, not rewritten)

- Fused QKV: Tier S (fixed cond, 8/8 bitwise, pixels identical), but DiT +1.46%
  < 2% gate → **NOT_ADMITTED** in 1.0.
- Forced CK attention: faster but trajectory changed → **Tier R**.
- 2048² Fused QKV: negative DiT result.
- hipBLASLt/rocBLAS sweep: 1.0 marked INCONCLUSIVE due to 8×5×7 check error.
- TE cross-process nondeterminism; 30×1024 + 5×2048 soak only; exact-head CI red
  inherited from base branch; final 1.0 admission = NONE_ADMITTED.

## Corrections made in 1.1 (with evidence)

1. **Sweep checker bug**: the code read bf16 device output (2 bytes/elem) into a
   `float` array. The GEMM layout itself was correct. Fixed with bf16 decoding and
   an independent integer reference + transpose negative control. Both rocBLAS
   and hipBLASLt now print `LAYOUT_CHECK PASS`.
2. **Doctor weight set**: `bench/linux_w7900/doctor.py` requires a non-turbo INT8
   file that the Linux lab never downloaded; this produced a false FAIL. The
   actual checkpoint set is verified by `MODEL_IDENTITY_MANIFEST.json` (SHA256).
3. **BF16 "stack drift" is algorithm selection**: 1.0 observed 52 TFLOPS square
   BF16 GEMM on the current stack. TunableOp finds rocBLAS `-1140856079`, reaching
   68.8/71.6/72.8 TFLOPS and recovering 40-step from 63.66 s to 53.68 s. This is
   a legitimate performance recovery but a Tier-R numerical change.
4. **Fused QKV is additive with XOR GEMM**: 1.44% + 3.3% ≈ 4.73% DiT, pixel exact.

## Unresolved / NOT_RUN

Split-K, query-chunked exact attention kernels, MLP streaming, HIP Graph,
torch.compile, 24-prompt image set, CPU OpenVINO TE, RX 7900 XTX physical tests.
