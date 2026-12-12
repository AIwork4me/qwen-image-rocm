# Report 7 — Why A7 Wins or Loses (FAC24-FAC26)

All statements below are tied to recorded evidence: kernel source, compiler
metadata, cached code objects, and the Track P / E0060 measurement set.
Profiler counter access on this WSL2 host is restricted (rocprofiler
injection has a documented crash history on this machine — see
host-gpu-hang-risk memory); where a profiler metric is unavailable it is
marked NOT_AVAILABLE rather than estimated.

## Where A7 wins
- **vs FA05 (Repeerc RDNA3 rocwmma): 1.67–2.26× everywhere.**
  Evidence: FA05 is a 2024 single-kernel WMMA design — 16×16×16 rocWMMA tiles,
  N_WAVES=16 block (512 threads), BSHD persistent grid padded to 96 CUs,
  fp32 accumulators, single config (Br64/Bc128; best swept config Br128/Bc128
  still ≥1.9× behind A7 at large shapes — E0060). Its bf16 P/V handling also
  costs accuracy (41–55% beyond 1-ULP RMS-floor). A7's Triton pipeline
  (BLOCK_M 128 × BLOCK_N 64, stages=3 software pipelining, exp2 path in PERF)
  simply out-engineers it on the same hardware.
- **Pure-kernel at long sequences**: A7 PERF kernel beats FA02's kernel at
  UPL/BDA/RLG (−8.1% at RLG: 71.4 vs 77.7 ms). A7's tuning density on this
  exact workload family (E0009/E0010 factorial campaign) shows up here.

## Where A7 loses
- **Operator level vs FA02 on 4/4 workpoints.** The measured gap decomposes:
  - *Layout*: A7's operator path pays BHSD permute-views + output permute-copy
    (qaf_common.run_a7) because its Triton kernel consumes (B,H,L,D) while the
    product call convention is (B,N,H*D). FA02's dao_ai kernel consumes BSHD
    natively — zero conversion. BDU kernel-only gap (FA02 4.123 vs PERF 4.573,
    −10%) plus zero layout cost vs ~0.5 ms conversion cost explains the BDU
    operator flip; at RLG the kernel advantage (−6.2 ms) is mostly eaten by
    the same conversions (~+2 ms) plus FA02's larger kernel-side lead at
    short sequence lengths.
  - *BDU specifically*: A7's BLOCK_M=128 tile underfills at Q=4096/32 heads
    with 96 CUs; FA02's tuned-for-gfx1100 config (BLOCK_M 128, BLOCK_N 64,
    waves_per_eu=6, warps 8, stages 1, LDS 32 KB — cached-kernel metadata)
    schedules better at this size.
- **STRICT vs FA02 everywhere**: STRICT forgoes exp2 + mask-elimination
  (bitwise-locked to v1 numerics). The E-factor is worth ~9% and M-factor
  ~18% (QIR-A7-F0 E0009); FA02 effectively runs an exp2-style fast path,
  so the like-for-like comparison for STRICT is against a faster-math rival
  within the same numerical quality class (both 2.3e-3 rel_l2).

## Where A7 can improve (input for T8+ decisions — not executed this mission)
1. **BSHD-native entry/exit** (biggest lever): accept (B,N,H,D)/product
   layout directly in the Triton kernel via stride tricks, eliminating the
   operator-level permute+copy. Estimated recovery: the 0.5–2 ms/operator
   call conversion overhead — enough to flip UPL/RLG to A7 and contest BDA.
2. BDU-class scheduling: adaptive BLOCK_M (64) below Q≈6k, keeping stages=3.
3. The 8% kernel-only lead at RLG shows headroom in long-seq wave
   quantization; a waves_per_eu-style scheduler hint (as FA02 uses) is the
   corresponding Triton-side control (num_stages/warp specialization).

## Resource comparison (static, code-object level)
- A7 T4/T7: VGPR=256 saturated, stages=3 uses 64 KB LDS (E0011, inherited;
  NOT re-measured this session → marked as historical evidence).
- FA02 attn_fwd@gfx1100: warps 8, stages 1, LDS 32 KB (cached-kernel
  metadata, E0043/attribution JSON). VGPR count NOT_AVAILABLE from cache
  artifacts (msgpack-encoded notes; no profiler on this host).
- FA05: single .so, gfx1100 code object, fwd_kernel<16/32-waves> templates;
  register pressure NOT_AVAILABLE (no disassembly budget spent).
