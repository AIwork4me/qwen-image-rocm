# Report 2 — Backend Qualification (FAC04/FAC06-FAC08)

| Backend | Version | Commit / Source | gfx1100 | BF16 | Real GPU dispatch | Coverage | Status |
|---|---|---|---|---|---|---|---|
| FA01 ROCm FA2 CK | flash-attention 2.8.4 (tridao) | fa_tar @2.8.4 tarball + composable_kernel develop (bounded bring-up) | build path exists (allowed_archs incl. gfx1100, RDNA bf16 CK_TILE override chain) | intended | NOT ACHIEVED this session | 0/4 | BUILD_BLOCKED (version-skew: develop fmha example requires develop ck_tile headers; coherent full-tree fetch infeasible on this network within budget — evidence in logs/fa01_build.log, codeload partial 55MB rc=92 then 72MB+ retry) |
| FA02 Official Triton AMD FA2 | flash_attn 2.8.4 + AITER dao_ai @d03934f6 | wheel sha256 aa7d8f2f…57670 + 13-file kernel carrier | YES (explicit gfx1100 tuning branch, fwd_prefill.py:78,195) | YES | VERIFIED (E0043: 0 torch fallback + triton cache `attn_fwd` target hip/gfx1100 warp32, warps8 stages1 LDS32KB) | 4/4 | **QUALIFIED** |
| FA03 PyTorch Flash SDPA (AOTriton) | torch 2.14.0+rocm10.2.0 / aotriton_v2 0.14.50 | wheel | claimed by guard string | claimed | REFUTED at runtime: 16/16 configs `hipErrorInvalidImage`/NoKernel (E0038-E0040) | 0/4 | ENVIRONMENT_INCOMPATIBLE (guard claims gfx1100; wheel ships gfx94x-only fmha images; rocm_sdk_device_gfx1100 RECORD has zero aotriton assets) |
| FA04 PyTorch Flash SDPA (CK) | same wheel, TORCH_ROCM_FA_PREFER_CK=1 | wheel | — | — | identical failure pattern to FA03 (E0040); no CK flash lib in wheel | 0/4 | ARCH_UNSUPPORTED (no CK SDPA library in this build) |
| FA05 RDNA3 rocwmma FA2 | flash-attention-v2-RDNA3-minimal | 76d4433 (2024-08-25) + rocWMMA 97562d3 | YES (96CU persistent grid, native WMMA) | YES | VERIFIED (E0043: 0 torch fallback + .so contains amdgcn-amd-amdhsa--gfx1100 code object + fwd_kernel<…,hip_bfloat16> symbols) | 4/4 | PARTIALLY_SUPPORTED → perf-eligible, **NUMERICAL_FAIL** vs frozen gate (rel_l2 1.28-1.78e-2 > 0.01; 41-55% beyond 1-ULP RMS-floor) |
| A7 STRICT (T4) | frozen | triton_fa_factorial.py sha256 08cbae70…496d09 | YES | YES | VERIFIED (E0043 + QIR-A7-F0 E0022/E0034) | 4/4 | FROZEN COMPETITOR |
| A7 PERF (T7) | frozen | same artifact | YES | YES | VERIFIED | 4/4 | FROZEN COMPETITOR |

## Notes
- FA02 install path is a build-of-record, not a package mutation: flash_attn 2.8.4
  pure-python wheel (triton backend) + minimal AITER kernel carrier
  (`~/qir/a7_fa2/fa2_site`, PYTHONPATH-scoped; `_triton` stub replaces a
  build-time-only generated module; FA3/gluon path not carried). Research venv
  untouched. All carrier modifications are documented in
  compatibility_patches/fa02_minimal_aiter/.
- FA05 build required build-dependency compatibility patches (thrust shim,
  rocWMMA host-pass block-dim guard) — competitor kernel sources unmodified;
  patches under compatibility_patches/.
- R0 (ComfyUI sub_quad) participates as historical anchor only, excluded from
  the FlashAttention championship per mission charter.
