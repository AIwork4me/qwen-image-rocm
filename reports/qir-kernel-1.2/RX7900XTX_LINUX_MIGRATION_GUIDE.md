# Linux RX 7900 XTX 24 GB Migration Guide (QIR-KERNEL-1.2)

Status of evidence:

| level | status |
|---|---|
| W7900 physical PASS (this mission) | **YES** — all numbers in this repo were measured on gfx1100 W7900-class 48 GiB |
| W7900 memory-budget proxy (22 GiB / 16 GiB) | **PASS** — measured 18.96 GB / 16.25 GB device peaks |
| RX 7900 XTX physical PASS | **NOT_QUALIFIED** — no XTX was available; this guide is a plan, not a result |

Do not present the W7900 proxy as XTX validation.

## 1. What carries over without retuning

* **Architecture**: both are gfx1100, 96 CU, wave32, 16-byte LDS pad, INT8 WMMA.
  The QIR CTA_Q=64 patch is a pure source change
  (`patches/qir-kernel-1.2/attention_ctaq64.patch`); it compiles for any gfx11.
* **T=1 CausalConv3d → 2D specialization**: architecture-independent PyTorch
  dispatch; it was bitwise on this stack and should be re-verified bitwise on
  the XTX with the frozen latent.
* **Residency profiles**: releasing the DiT before VAE and empty_cache between
  decoder stages are allocator behaviours; the *peak bytes* will differ.
* **Frozen datasets**: `campaign/qir-kernel-1.2/frozen/` (conditioning + real
  latents) reproduces the reference pixels on any gfx1100 with the same
  ComfyUI/ROCm/torch pins.

## 2. What must be re-measured on an XTX

1. **Attention tile choice**: re-run
   `python bench/qir_kernel_lab/attn12_bench.py --dump <real XTX dump> ...`
   and compare CTA_Q 64 vs 128. The 1% W7900 win is small; the XTX has higher
   clocks and the same CU count, so a different winner is possible. Confirm
   bitwise output before accepting any schedule.
2. **MIOpen find-db**: never copy the W7900 find-db. Rebuild per
   GPU SKU + ROCm + MIOpen + shape + dtype. The VAE convs currently use the
   MIOpen naive solver on W7900; an XTX find may select different solvers with
   different numerics (Tier N) and workspace.
3. **Peak memory**: measure exact bytes (sysfs `mem_info_vram_used` via the
   rocm-smi BDF resolution used by `qir12_lab`). The 24 GB XTX has ~22.3 GiB
   usable; the 22 GiB profile measured 17.66 GiB on W7900, leaving ≈4.6 GiB
   headroom, but verify.
4. **DiT reload cost**: PCIe/host page-cache behaviour differs; re-measure the
   +1.0 s/image reload on the target system and include it in throughput.
5. **DiT kernel tuning**: the XOR-GEMM / fused-QKV results are shape- and
   device-dependent; re-run the QIR GEMM autotune on XTX if you enable
   `QIR_GEMM11`.

## 3. Expected performance envelope (do not treat as XTX claims)

W7900 measured: 1024² cached 874 ms, 2048² cached 5008 ms, VAE 2048² 2.21 s
(untiled, conv2d), 22 GiB profile 18.96 GB, 16 GiB profile 16.25 GB.
The XTX has a higher boost clock but a narrower memory subsystem; expect the
compute-bound INT8 attention and GEMM to scale roughly with clock (≤~10%),
while VAE im2col bandwidth may differ.

## 4. Software pin

Keep the QIR-KERNEL-1.2 stack: ROCm 7.2.4 userspace, torch
2.10.0+rocm7.2.4, ComfyUI `b5a4321`, comfy-kitchen 0.2.40 (+ the attention
patch built from 0.2.42 source). The QIR integrations are opt-in env vars; no
ComfyUI production default is changed.

## 5. CPU text encoder

Contract C is **NOT_ESTABLISHED** on W7900 (no OpenVINO runtime). For XTX
deployments the agreed architecture is CPU OpenVINO Qwen3-VL + GPU DiT/VAE.
When the OpenVINO TE is admitted, the interface is:
conditioning tensor `[1, seq, 4096]` (text encoder output, CPU→GPU transfer),
then the frozen QIR pipeline. Do not report Contract C until that integration
is measured end-to-end with a fresh prompt.

## 6. Rollback and recovery

* Disable every QIR feature by unsetting `QIR_GEMM11`, `QIR_FUSE_QKV`,
  `QIR12_ATTN_LIB`, `QIR12_VAE_CONV2D`, `QIR12_VAE_STAGE_EMPTY`,
  `QIR12_DROP_FUSED` — the stock ComfyUI path returns.
* The only numeric-changing switch is NONE of the above (all are bitwise);
  `QIR12_VAE_CONV2D` was bitwise-verified here, but re-verify on XTX before
  calling it Tier S.
* If the 22 GiB profile OOMs on a different driver, fall back to the tiled
  memory-only profile (10.15 GB at 11.3 s) and record the quality tier.

## 7. Acceptance checklist for a real XTX run

- [ ] exact hardware identity + ROCm/torch/ComfyUI pins in ENVIRONMENT_LOCK
- [ ] attention dump at 2048² cached step; bitwise candidate check
- [ ] frozen-latent VAE decode bitwise (1024², 2048²) with conv2d specialization
- [ ] 22 GiB peak bytes ≤ 22 GiB, 3 consecutive 2048² images
- [ ] 100 × 1024² + 20 × 2048² soak with 0 failures
- [ ] Contract C fresh-prompt E2E with the admitted CPU TE
